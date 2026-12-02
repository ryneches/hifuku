"""The WGSL likelihood kernels against the CPU engine, within derived bounds."""
import math

import numpy as np
import pytest

from hifuku.precision import coarser, pruning_log_error
from hifuku.pruning import pattern_log_likelihoods as cpu_patterns
from hifuku.substitution import gtr, jc69, lg
from tests.likelihood_cases import random_case
from tests.wgsl_support import needs_device

pytestmark = needs_device

MODELS = {"jc69": (jc69, "DNA"), "gtr": (lambda: gtr(
    np.array([1.0, 2.0, 0.5, 1.5, 1.0, 0.8]), np.array([0.3, 0.2, 0.25, 0.25])), "DNA"),
    "lg": (lg, "AA")}


def _kind():
    from hifuku.cpu_backend import CpuBackend
    from hifuku.wgsl.likelihood import PRECISION
    return coarser(CpuBackend().caps.precision["logL"], PRECISION["logL"])


def _assert_patterns_agree(tree, aln, model):
    from hifuku.wgsl.likelihood import pattern_log_likelihoods
    got = pattern_log_likelihoods(tree, aln, model)
    want = cpu_patterns(tree, aln, model)
    kind = _kind()
    for p, (a, b) in enumerate(zip(got, want)):
        bound = (pruning_log_error(tree.n_leaves, model.n_states, kind, abs(a))
                 + pruning_log_error(tree.n_leaves, model.n_states, kind, abs(b)))
        assert abs(a - b) <= bound, (p, a, b, bound)


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("n_taxa", [4, 32, 96])
def test_patterns_agree_with_the_cpu_engine(tmp_path, name, n_taxa):
    make, seq_type = MODELS[name]
    tree, aln = random_case(tmp_path, n_taxa, 300, seq_type, seed=n_taxa)
    _assert_patterns_agree(tree, aln, make())


def test_long_branches_need_rescaling_and_agree(tmp_path):
    tree, aln = random_case(tmp_path, 64, 200, "DNA", seed=5, lengths=(1.0, 5.0))
    _assert_patterns_agree(tree, aln, jc69())


def test_short_branches_agree(tmp_path):
    tree, aln = random_case(tmp_path, 64, 200, "DNA", seed=6, lengths=(1e-6, 1e-3))
    _assert_patterns_agree(tree, aln, jc69())


def test_two_and_three_taxa(tmp_path):
    for n_taxa in (2, 3):
        tree, aln = random_case(tmp_path, n_taxa, 40, "DNA", seed=n_taxa)
        _assert_patterns_agree(tree, aln, jc69())


def test_one_and_sixty_five_patterns(tmp_path):
    for n_sites in (1, 65):
        tree, aln = random_case(tmp_path, 16, n_sites, "AA", seed=n_sites)
        _assert_patterns_agree(tree, aln, lg())


def test_chunked_values_equal_unchunked_values(tmp_path):
    from hifuku.wgsl.likelihood import site_values
    tree, aln = random_case(tmp_path, 24, 300, "DNA", seed=8)
    whole = site_values(tree, aln, jc69())
    parts = site_values(tree, aln, jc69(), chunk_patterns=7)
    assert np.array_equal(whole, parts)


def test_a_tree_too_large_for_one_pattern_is_refused(tmp_path, monkeypatch):
    import hifuku.wgsl.likelihood as likelihood
    tree, aln = random_case(tmp_path, 24, 10, "DNA", seed=9)
    monkeypatch.setattr(likelihood, "storage_limit", lambda: 16)
    with pytest.raises(ValueError, match="storage"):
        likelihood.site_values(tree, aln, jc69())


def test_a_zero_likelihood_pattern_is_finite(tmp_path):
    from hifuku.alignment import load_alignment
    from hifuku.taxa import TaxonTable
    from hifuku.tree_io import read_tree
    from hifuku.wgsl.likelihood import pattern_log_likelihoods
    fasta = tmp_path / "z.fasta"
    fasta.write_text(">A\nAC\n>B\nCC\n>C\nAC\n")
    table = TaxonTable()
    tree = read_tree("((A:0.0,B:0.0):0.0,C:0.1)", table, from_string=True)
    values = pattern_log_likelihoods(tree, load_alignment(str(fasta), table), jc69())
    assert np.all(np.isfinite(values))


def test_the_matrices_are_the_cpu_engines(tmp_path):
    from hifuku.wgsl.likelihood import transition_matrices
    tree, aln = random_case(tmp_path, 12, 10, "DNA", seed=10)
    model = jc69()
    P = transition_matrices(tree, model)
    for b in range(tree.n_nodes - 1):
        assert np.array_equal(P[b], model.p_t(float(tree.edge_len[b])).astype(np.float32))


def test_a_model_that_does_not_fit_is_refused(tmp_path):
    from hifuku.wgsl.likelihood import pattern_log_likelihoods
    tree, aln = random_case(tmp_path, 4, 10, "AA", seed=11)
    with pytest.raises(ValueError, match="20-state"):
        pattern_log_likelihoods(tree, aln, jc69())
