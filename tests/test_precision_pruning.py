"""The rounding bound of float32 pruning holds, and is not vacuous."""
import numpy as np
import pytest

from hifuku.precision import pruning_log_error
from hifuku.pruning import pattern_log_likelihoods
from hifuku.substitution import gtr, jc69, lg
from tests.likelihood_cases import random_case, reference_pattern_log_likelihoods

MODELS = {"jc69": (jc69, "DNA"), "gtr": (lambda: gtr(
    np.array([1.0, 2.0, 0.5, 1.5, 1.0, 0.8]), np.array([0.3, 0.2, 0.25, 0.25])), "DNA"),
    "lg": (lg, "AA")}


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("n_taxa", [4, 32, 96])
def test_the_cpu_engine_is_within_the_bound(tmp_path, name, n_taxa):
    make, seq_type = MODELS[name]
    model = make()
    tree, aln = random_case(tmp_path, n_taxa, 200, seq_type, seed=n_taxa)
    got = pattern_log_likelihoods(tree, aln, model)
    exact = reference_pattern_log_likelihoods(tree, aln, model)
    for value, ref in zip(got, exact):
        bound = (pruning_log_error(tree.n_leaves, model.n_states, "float32", abs(value))
                 + pruning_log_error(tree.n_leaves, model.n_states, "float64", abs(ref)))
        assert abs(value - ref) <= bound, (value, ref, bound)


def test_the_bound_is_not_vacuous():
    assert pruning_log_error(64, 4, "float32", 30.0) < 1e-3
    assert pruning_log_error(64, 20, "float32", 80.0) < 1e-3


def test_the_bound_grows_with_the_tree_and_the_states():
    assert pruning_log_error(64, 4, "float32", 1.0) < pruning_log_error(128, 4, "float32", 1.0)
    assert pruning_log_error(64, 4, "float32", 1.0) < pruning_log_error(64, 20, "float32", 1.0)


def test_a_tree_past_the_bound_is_refused():
    with pytest.raises(ValueError, match="k u reaches 1"):
        pruning_log_error(10**6, 20, "float32", 1.0)
