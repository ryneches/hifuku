"""
Tests: substitution models and CPU Felsenstein pruning.

Substitution model tests validate shape, normalization, detailed balance,
and that P(t) matches scipy.linalg.expm on an independently-built Q matrix.

Pruning tests use two independent reference implementations:
  - Closed-form JC69 formula (2-taxon case).
  - Direct scipy.linalg.expm + iterative Felsenstein traversal (general case).
Both references are computed without calling hifuku.pruning, so agreement
confirms correctness of the EigenDecomp path and the traversal order.

Ref: felsenstein1981pruning, tavare1986gtr, ayres2019beagle3.
"""

from __future__ import annotations

import math
import textwrap

import numpy as np
import pytest
from scipy.linalg import expm

from hifuku.alignment import load_alignment
from hifuku.pruning import _DNA_TIP_LUT, _tip_partials_dna, log_likelihood
from hifuku.substitution import EigenDecomp, _N_DNA, jc69, gtr
from hifuku.taxa import TaxonTable
from hifuku.tree_io import read_tree


# ---------------------------------------------------------------------------
# Fixtures

@pytest.fixture
def jc_model() -> EigenDecomp:
    return jc69()


@pytest.fixture
def gtr_uniform() -> EigenDecomp:
    """GTR with equal rates and frequencies ≡ JC69."""
    return gtr(np.ones(6), np.full(4, 0.25))


@pytest.fixture
def gtr_custom() -> EigenDecomp:
    """GTR with non-trivial rates and frequencies."""
    rates = np.array([1.0, 2.0, 0.5, 1.5, 1.0, 0.8])
    freqs = np.array([0.3, 0.2, 0.25, 0.25])
    return gtr(rates, freqs)


# ---------------------------------------------------------------------------
# Helper: build Q matrix explicitly (for reference comparisons)

def _jc69_q() -> np.ndarray:
    Q = np.full((4, 4), 1.0 / 3.0)
    np.fill_diagonal(Q, -1.0)
    return Q


def _gtr_q(rates: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    """Build and normalize the GTR Q matrix without using hifuku.substitution."""
    from hifuku.substitution import _GTR_RATE_IDX
    freqs = freqs / freqs.sum()
    Q = np.zeros((4, 4))
    for i in range(4):
        for j in range(4):
            if i != j:
                Q[i, j] = rates[_GTR_RATE_IDX[(i, j)]] * freqs[j]
    np.fill_diagonal(Q, -Q.sum(axis=1))
    mean_rate = -np.dot(freqs, np.diag(Q))
    return Q / mean_rate


# ---------------------------------------------------------------------------
# Helper: independent Felsenstein reference via expm

def _tip_partial_from_code(code: int) -> np.ndarray:
    """4-bit DNA code → (4,) float64 partial."""
    return np.array([(code >> s) & 1 for s in range(4)], dtype=np.float64)


def _reference_logL(tree, alignment, Q, freqs):
    """
    Reference log-likelihood via scipy.linalg.expm and iterative post-order.

    This is an independent implementation used to validate hifuku.pruning.
    """
    aln_map = {lbl: j for j, lbl in enumerate(alignment.index.labels)}
    n_patterns = alignment.patterns.shape[1]
    n_nodes = tree.n_nodes

    # Initialise partials (float64)
    partials = [None] * n_nodes

    # Tip partials
    for i in range(tree.n_leaves):
        local = aln_map[tree.names[i]]
        codes = alignment.patterns[local, :]  # (n_patterns,) uint8
        tip = np.array([_tip_partial_from_code(int(c)) for c in codes])
        partials[i] = tip.T  # (4, n_patterns)

    # Post-order: internals from n_nodes-2 down to n_leaves (D-007)
    for k in range(n_nodes - 2, tree.n_leaves - 1, -1):
        lc = int(tree.left_child[k])
        rc = int(tree.right_child[k])
        P_l = expm(Q * tree.edge_len[lc])
        P_r = expm(Q * tree.edge_len[rc])
        partials[k] = (P_l @ partials[lc]) * (P_r @ partials[rc])

    # Root reduction
    root = tree.root
    lc = int(tree.left_child[root])
    rc = int(tree.right_child[root])
    P_l = expm(Q * tree.edge_len[lc])
    P_r = expm(Q * tree.edge_len[rc])
    root_partial = (P_l @ partials[lc]) * (P_r @ partials[rc])

    site_L = freqs @ root_partial  # (n_patterns,)
    site_logL = np.log(site_L)
    return float(np.dot(alignment.weights.astype(float), site_logL))


# ---------------------------------------------------------------------------
# Substitution model tests

class TestJC69:
    def test_n_states(self, jc_model):
        assert jc_model.n_states == 4

    def test_freqs_uniform(self, jc_model):
        np.testing.assert_allclose(jc_model.freqs, 0.25, atol=1e-14)

    def test_p_t_identity_at_zero(self, jc_model):
        P = jc_model.p_t(0.0)
        np.testing.assert_allclose(P, np.eye(4), atol=1e-12)

    def test_p_t_rows_sum_to_one(self, jc_model):
        P = jc_model.p_t(0.3)
        np.testing.assert_allclose(P.sum(axis=1), 1.0, atol=1e-12)

    def test_p_t_nonnegative(self, jc_model):
        P = jc_model.p_t(0.5)
        assert np.all(P >= -1e-14)

    def test_p_t_matches_expm(self, jc_model):
        """P(t) from EigenDecomp must match scipy.linalg.expm(Q*t)."""
        Q = _jc69_q()
        t = 0.15
        P_ref = expm(Q * t)
        P_hif = jc_model.p_t(t)
        np.testing.assert_allclose(P_hif, P_ref, atol=1e-10)

    def test_p_t_closed_form(self, jc_model):
        """P(0.1) matches the analytic JC69 formula."""
        t = 0.1
        alpha = math.exp(-4 * t / 3)
        p_ii = (1 + 3 * alpha) / 4
        p_ij = (1 - alpha) / 4
        P = jc_model.p_t(t)
        for i in range(4):
            for j in range(4):
                expected = p_ii if i == j else p_ij
                assert abs(P[i, j] - expected) < 1e-12, (
                    f"P[{i},{j}] = {P[i,j]:.6f}, expected {expected:.6f}"
                )

    def test_p_t_limit_large_t(self, jc_model):
        """P(t) → stationary distribution matrix as t → ∞."""
        P = jc_model.p_t(1e4)
        for i in range(4):
            np.testing.assert_allclose(P[i], 0.25, atol=1e-8)


class TestGTR:
    def test_n_states(self, gtr_custom):
        assert gtr_custom.n_states == 4

    def test_freqs_sum_to_one(self, gtr_custom):
        assert abs(gtr_custom.freqs.sum() - 1.0) < 1e-14

    def test_p_t_rows_sum_to_one(self, gtr_custom):
        P = gtr_custom.p_t(0.2)
        np.testing.assert_allclose(P.sum(axis=1), 1.0, atol=1e-11)

    def test_p_t_identity_at_zero(self, gtr_custom):
        P = gtr_custom.p_t(0.0)
        np.testing.assert_allclose(P, np.eye(4), atol=1e-11)

    def test_p_t_matches_expm(self, gtr_custom):
        rates = np.array([1.0, 2.0, 0.5, 1.5, 1.0, 0.8])
        freqs = np.array([0.3, 0.2, 0.25, 0.25])
        Q = _gtr_q(rates, freqs)
        t = 0.25
        P_ref = expm(Q * t)
        P_hif = gtr_custom.p_t(t)
        np.testing.assert_allclose(P_hif, P_ref, atol=1e-10)

    def test_detailed_balance(self, gtr_custom):
        """π_i Q_ij = π_j Q_ji for all i,j (time-reversibility)."""
        rates = np.array([1.0, 2.0, 0.5, 1.5, 1.0, 0.8])
        freqs = np.array([0.3, 0.2, 0.25, 0.25])
        Q = _gtr_q(rates, freqs)
        freqs = freqs / freqs.sum()
        for i in range(4):
            for j in range(4):
                if i != j:
                    lhs = freqs[i] * Q[i, j]
                    rhs = freqs[j] * Q[j, i]
                    assert abs(lhs - rhs) < 1e-12

    def test_uniform_gtr_equals_jc69(self, gtr_uniform, jc_model):
        """GTR with equal rates and frequencies must reproduce JC69 P(t)."""
        t = 0.2
        np.testing.assert_allclose(gtr_uniform.p_t(t), jc_model.p_t(t), atol=1e-11)

    def test_invalid_rates_raises(self):
        with pytest.raises(ValueError):
            gtr(np.array([-1.0, 1, 1, 1, 1, 1]), np.full(4, 0.25))

    def test_invalid_freqs_raises(self):
        with pytest.raises(ValueError):
            gtr(np.ones(6), np.array([0.0, 0.25, 0.5, 0.25]))


# ---------------------------------------------------------------------------
# Tip-partial LUT test

class TestTipPartialLUT:
    def test_a_code(self):
        # A = code 1 = bit 0 set → state 0 = 1.0, rest 0.0
        np.testing.assert_array_equal(_DNA_TIP_LUT[1], [1, 0, 0, 0])

    def test_c_code(self):
        np.testing.assert_array_equal(_DNA_TIP_LUT[2], [0, 1, 0, 0])

    def test_g_code(self):
        np.testing.assert_array_equal(_DNA_TIP_LUT[4], [0, 0, 1, 0])

    def test_t_code(self):
        np.testing.assert_array_equal(_DNA_TIP_LUT[8], [0, 0, 0, 1])

    def test_n_code(self):
        # N = gap = code 15 = all bits set → all states
        np.testing.assert_array_equal(_DNA_TIP_LUT[15], [1, 1, 1, 1])

    def test_r_code(self):
        # R = A+G = code 5 (bits 0 and 2)
        np.testing.assert_array_equal(_DNA_TIP_LUT[5], [1, 0, 1, 0])

    def test_tip_partials_shape(self):
        patterns = np.array([[1, 2], [4, 8]], dtype=np.uint8)
        result = _tip_partials_dna(patterns)
        assert result.shape == (2, 4, 2)
        assert result.dtype == np.float32


# ---------------------------------------------------------------------------
# Pruning tests

DNA_2TAX = textwrap.dedent("""\
    >A
    A
    >B
    A
""")

DNA_3TAX = textwrap.dedent("""\
    >A
    AAACCCT
    >B
    AAACCCT
    >C
    TTTCCCT
""")

DNA_4TAX = textwrap.dedent("""\
    >A
    AAACCCT
    >B
    AAACCCT
    >C
    TTTCCCT
    >D
    TTTGGGG
""")

DNA_LONG_BRANCH = textwrap.dedent("""\
    >A
    ACGTACGT
    >B
    ACGTACGT
""")


def _write_fasta(tmp_path, name, content):
    p = tmp_path / name
    p.write_text(content)
    return p


class TestPatternLogLikelihoods:
    """The log-likelihood of each site pattern, whose weighted sum is the total."""

    _ALN = textwrap.dedent("""\
        >A
        AACGTTAC
        >B
        AACGTAAC
        >C
        AGCGTAAT
        >D
        GACGTAAT
    """)

    def _fixture(self, tmp_path):
        tt = TaxonTable()
        tree = read_tree("((A:0.1,B:0.2):0.05,(C:0.15,D:0.1):0.05)", tt,
                         from_string=True)
        aln = load_alignment(_write_fasta(tmp_path, "p.fa", self._ALN), tt)
        return tree, aln

    def test_one_value_per_pattern(self, tmp_path, jc_model):
        from hifuku.pruning import pattern_log_likelihoods
        tree, aln = self._fixture(tmp_path)
        values = pattern_log_likelihoods(tree, aln, jc_model)
        assert values.shape == (aln.patterns.shape[1],)
        assert values.dtype == np.float64
        assert np.all(values < 0.0)

    def test_the_weighted_sum_is_the_log_likelihood(self, tmp_path, gtr_custom):
        from hifuku.pruning import pattern_log_likelihoods
        tree, aln = self._fixture(tmp_path)
        values = pattern_log_likelihoods(tree, aln, gtr_custom)
        total = float(np.dot(aln.weights.astype(np.float64), values))
        assert total == log_likelihood(tree, aln, gtr_custom)


class TestLogLikelihood:
    def test_returns_finite_float(self, tmp_path, jc_model):
        tt = TaxonTable()
        tree = read_tree("(A:0.1,B:0.1)", tt, from_string=True)
        aln_path = _write_fasta(tmp_path, "aln.fa", DNA_2TAX)
        aln = load_alignment(aln_path, tt)
        result = log_likelihood(tree, aln, jc_model)
        assert isinstance(result, float)
        assert math.isfinite(result)

    def test_2taxon_jc69_closed_form(self, tmp_path, jc_model):
        """
        2-taxon tree A:0.1, B:0.1, both observe state A (1 site).
        Compare against the closed-form JC69 formula.

        L = (1/4) * (P_AA^2 + 3 * P_CA^2)
        where P_AA = (1 + 3*exp(-4t/3))/4, P_CA = (1 - exp(-4t/3))/4, t=0.1.

        Ref: felsenstein1981pruning.
        """
        t = 0.1
        alpha = math.exp(-4 * t / 3)
        p_ii = (1 + 3 * alpha) / 4
        p_ij = (1 - alpha) / 4
        L_expected = 0.25 * (p_ii ** 2 + 3 * p_ij ** 2)
        logL_expected = math.log(L_expected)

        tt = TaxonTable()
        tree = read_tree("(A:0.1,B:0.1)", tt, from_string=True)
        aln_path = _write_fasta(tmp_path, "2t.fa", DNA_2TAX)
        aln = load_alignment(aln_path, tt)

        result = log_likelihood(tree, aln, jc_model)
        assert abs(result - logL_expected) < 1e-6, (
            f"logL={result:.8f}, expected={logL_expected:.8f}"
        )

    def test_identical_seqs_higher_logL_than_different(self, tmp_path, jc_model):
        """
        A tree where both leaves are identical should have higher logL than
        one where the sequences are maximally different (A vs T).
        """
        dna_same = textwrap.dedent("""\
            >A
            AAAA
            >B
            AAAA
        """)
        dna_diff = textwrap.dedent("""\
            >A
            AAAA
            >B
            TTTT
        """)
        tt_s = TaxonTable()
        tt_d = TaxonTable()
        tree_s = read_tree("(A:0.1,B:0.1)", tt_s, from_string=True)
        tree_d = read_tree("(A:0.1,B:0.1)", tt_d, from_string=True)
        aln_s = load_alignment(_write_fasta(tmp_path, "same.fa", dna_same), tt_s)
        aln_d = load_alignment(_write_fasta(tmp_path, "diff.fa", dna_diff), tt_d)
        logL_same = log_likelihood(tree_s, aln_s, jc_model)
        logL_diff = log_likelihood(tree_d, aln_d, jc_model)
        assert logL_same > logL_diff

    def test_3taxon_matches_expm_reference(self, tmp_path, jc_model):
        """
        3-taxon tree, 7-site alignment. Compare hifuku against independent
        scipy.linalg.expm reference.
        """
        tt = TaxonTable()
        tree = read_tree("(A:0.1,(B:0.1,C:0.1):0.05)", tt, from_string=True)
        aln_path = _write_fasta(tmp_path, "3t.fa", DNA_3TAX)
        aln = load_alignment(aln_path, tt)

        Q = _jc69_q()
        logL_ref = _reference_logL(tree, aln, Q, np.full(4, 0.25))
        logL_hif = log_likelihood(tree, aln, jc_model)
        assert abs(logL_hif - logL_ref) < 1e-4, (
            f"hifuku={logL_hif:.6f}, reference={logL_ref:.6f}"
        )

    def test_4taxon_matches_expm_reference(self, tmp_path, jc_model):
        """
        4-taxon balanced tree, 7-site alignment.
        """
        tt = TaxonTable()
        tree = read_tree("((A:0.1,B:0.1):0.05,(C:0.1,D:0.1):0.05)", tt, from_string=True)
        aln_path = _write_fasta(tmp_path, "4t.fa", DNA_4TAX)
        aln = load_alignment(aln_path, tt)

        Q = _jc69_q()
        logL_ref = _reference_logL(tree, aln, Q, np.full(4, 0.25))
        logL_hif = log_likelihood(tree, aln, jc_model)
        assert abs(logL_hif - logL_ref) < 1e-4, (
            f"hifuku={logL_hif:.6f}, reference={logL_ref:.6f}"
        )

    def test_4taxon_caterpillar_matches_expm_reference(self, tmp_path, jc_model):
        """
        4-taxon caterpillar tree - exercises the reversed pre-order traversal.
        """
        tt = TaxonTable()
        tree = read_tree("(((A:0.1,B:0.1):0.05,C:0.1):0.05,D:0.1)", tt, from_string=True)
        aln_path = _write_fasta(tmp_path, "cat.fa", DNA_4TAX)
        aln = load_alignment(aln_path, tt)

        Q = _jc69_q()
        logL_ref = _reference_logL(tree, aln, Q, np.full(4, 0.25))
        logL_hif = log_likelihood(tree, aln, jc_model)
        assert abs(logL_hif - logL_ref) < 1e-4, (
            f"hifuku={logL_hif:.6f}, reference={logL_ref:.6f}"
        )

    def test_gtr_4taxon_matches_expm_reference(self, tmp_path, gtr_custom):
        """
        GTR model on 4-taxon balanced tree.
        """
        tt = TaxonTable()
        tree = read_tree("((A:0.1,B:0.1):0.05,(C:0.1,D:0.1):0.05)", tt, from_string=True)
        aln_path = _write_fasta(tmp_path, "gtr4.fa", DNA_4TAX)
        aln = load_alignment(aln_path, tt)

        rates = np.array([1.0, 2.0, 0.5, 1.5, 1.0, 0.8])
        freqs = np.array([0.3, 0.2, 0.25, 0.25])
        Q = _gtr_q(rates, freqs)
        freqs_norm = freqs / freqs.sum()

        logL_ref = _reference_logL(tree, aln, Q, freqs_norm)
        logL_hif = log_likelihood(tree, aln, gtr_custom)
        assert abs(logL_hif - logL_ref) < 1e-4, (
            f"hifuku={logL_hif:.6f}, reference={logL_ref:.6f}"
        )

    def test_long_branch_no_underflow(self, tmp_path, jc_model):
        """
        Very long branch (t=100) exercises the rescaling path and must not
        produce -inf or NaN. Ref: ayres2019beagle3 (rescaling).
        """
        tt = TaxonTable()
        tree = read_tree("(A:100.0,B:100.0)", tt, from_string=True)
        aln_path = _write_fasta(tmp_path, "long.fa", DNA_LONG_BRANCH)
        aln = load_alignment(aln_path, tt)
        result = log_likelihood(tree, aln, jc_model)
        assert math.isfinite(result)

    def test_missing_taxon_raises(self, tmp_path, jc_model):
        """Tree leaf not in alignment → ValueError."""
        dna_only_a = textwrap.dedent("""\
            >A
            ACGT
        """)
        tt = TaxonTable()
        tree = read_tree("(A:0.1,B:0.1)", tt, from_string=True)
        aln_path = _write_fasta(tmp_path, "onlya.fa", dna_only_a)
        aln = load_alignment(aln_path, tt)
        with pytest.raises(ValueError, match="not found in alignment"):
            log_likelihood(tree, aln, jc_model)

    def test_weights_respected(self, tmp_path, jc_model):
        """
        logL with a 2-site alignment [AA, TT] where both sites are identical
        (weight 2 after compression) equals 2× the single-site logL.
        """
        dna_2site = textwrap.dedent("""\
            >A
            AA
            >B
            AA
        """)
        dna_1site = textwrap.dedent("""\
            >A
            A
            >B
            A
        """)
        tt2 = TaxonTable()
        tt1 = TaxonTable()
        tree2 = read_tree("(A:0.1,B:0.1)", tt2, from_string=True)
        tree1 = read_tree("(A:0.1,B:0.1)", tt1, from_string=True)
        aln2 = load_alignment(_write_fasta(tmp_path, "2s.fa", dna_2site), tt2)
        aln1 = load_alignment(_write_fasta(tmp_path, "1s.fa", dna_1site), tt1)
        logL2 = log_likelihood(tree2, aln2, jc_model)
        logL1 = log_likelihood(tree1, aln1, jc_model)
        assert abs(logL2 - 2 * logL1) < 1e-10
