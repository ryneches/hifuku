"""
Tests: amino-acid substitution models and CPU Felsenstein pruning for proteins.

Covers:
  - LG/WAG/JTT model construction (20 states, stochastic rows, detailed balance)
  - CPU log_likelihood on a synthetic 4-taxon protein alignment
  - Model/alignment type-mismatch validation
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from hifuku.alignment import load_alignment
from hifuku.pruning import _AA_TIP_LUT, _tip_partials_aa, log_likelihood
from hifuku.substitution import EigenDecomp, jc69, jtt, lg, wag
from hifuku.taxa import TaxonTable
from hifuku.tree_io import read_tree

_DATA = Path(__file__).parent.parent / "datasets" / "fixtures"
_AA_FA = _DATA / "minimal_aa_4taxon" / "min_aa.fa"
_AA_TREE = _DATA / "minimal_aa_4taxon" / "min_aa.ref.treefile"
_DNA_FA = _DATA / "minimal_4taxon" / "min.fa"
_DNA_TREE = _DATA / "minimal_4taxon" / "min.ref.treefile"

datasets_required = pytest.mark.skipif(
    not (_DATA / "minimal_aa_4taxon").exists(),
    reason="datasets/fixtures/minimal_aa_4taxon not present",
)


# ---------------------------------------------------------------------------
# Model construction


@pytest.mark.parametrize("model_fn", [lg, wag, jtt])
def test_model_is_20_state(model_fn):
    assert model_fn().n_states == 20


@pytest.mark.parametrize("model_fn", [lg, wag, jtt])
def test_p_t_identity_at_zero(model_fn):
    P = model_fn().p_t(0.0)
    np.testing.assert_allclose(P, np.eye(20), atol=1e-10)


@pytest.mark.parametrize("model_fn", [lg, wag, jtt])
def test_p_t_rows_sum_to_one(model_fn):
    P = model_fn().p_t(0.5)
    np.testing.assert_allclose(P.sum(axis=1), np.ones(20), atol=1e-10)


@pytest.mark.parametrize("model_fn", [lg, wag, jtt])
def test_detailed_balance(model_fn):
    """Reversible model: π_i Q_ij = π_j Q_ji (time-reversibility)."""
    model = model_fn()
    pi = model.freqs
    dt = 1e-6
    P = model.p_t(dt)
    Q = (P - np.eye(20)) / dt  # Q ≈ (P(dt) - I) / dt
    # Check upper triangle
    flux = pi[:, None] * Q           # flux[i,j] = π_i * Q_ij
    np.testing.assert_allclose(flux, flux.T, atol=1e-4)


# ---------------------------------------------------------------------------
# Tip-partial LUT


def test_aa_tip_lut_shape():
    assert _AA_TIP_LUT.shape == (21, 20)


def test_aa_tip_lut_one_hot():
    for i in range(20):
        assert _AA_TIP_LUT[i, i] == 1.0
        assert _AA_TIP_LUT[i].sum() == 1.0


def test_aa_tip_lut_ambig_all_ones():
    np.testing.assert_array_equal(_AA_TIP_LUT[20], np.ones(20))


def test_tip_partials_aa_shape():
    patterns = np.array([[0, 5, 19], [3, 20, 7]], dtype=np.uint8)  # (2, 3)
    out = _tip_partials_aa(patterns)
    assert out.shape == (2, 20, 3)
    assert out.dtype == np.float32


# ---------------------------------------------------------------------------
# CPU log_likelihood


@pytest.fixture
def aa_setup():
    pytest.importorskip("hifuku")  # always available
    if not _AA_FA.exists():
        pytest.skip("datasets/fixtures/minimal_aa_4taxon not present")
    tt = TaxonTable()
    aln = load_alignment(_AA_FA, tt)
    tree = read_tree(_AA_TREE, tt)
    return aln, tree


@datasets_required
@pytest.mark.parametrize("model_fn", [lg, wag, jtt])
def test_aa_logL_finite_negative(aa_setup, model_fn):
    aln, tree = aa_setup
    logL = log_likelihood(tree, aln, model_fn())
    assert np.isfinite(logL), f"{model_fn.__name__}: got non-finite logL={logL}"
    assert logL < 0.0


@datasets_required
def test_aa_alignment_loaded_as_aa(aa_setup):
    aln, _ = aa_setup
    assert aln.seq_type == "AA"


# ---------------------------------------------------------------------------
# Type-mismatch validation


@datasets_required
def test_dna_model_rejected_for_aa_alignment(aa_setup):
    aln, tree = aa_setup
    with pytest.raises(ValueError, match="20-state"):
        log_likelihood(tree, aln, jc69())


@datasets_required
def test_aa_model_rejected_for_dna_alignment():
    if not _DNA_FA.exists():
        pytest.skip("datasets/fixtures/minimal_4taxon not present")
    tt = TaxonTable()
    aln = load_alignment(_DNA_FA, tt)
    tree = read_tree(_DNA_TREE, tt)
    with pytest.raises(ValueError, match="4-state"):
        log_likelihood(tree, aln, lg())
