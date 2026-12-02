"""The WGSL likelihood kernels against the CPU engine, within derived bounds."""
import math

import numpy as np
import pytest

from hifuku.constants import UNIT_ROUNDOFF, WGSL_WORKGROUP_SIZE
from hifuku.precision import _gamma, coarser, pruning_log_error, weighted_product_log_error
from hifuku.pruning import pattern_log_likelihoods as cpu_patterns
from hifuku.substitution import gtr, jc69, lg
from hifuku.wgsl.arithmetic import ARITHMETICS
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


def test_site_likelihoods_below_the_floor_are_kept(tmp_path):
    # Many sites of a 200-taxon protein tree have log-likelihoods near -700,
    # below log(_SITE_L_FLOOR) = -690.8.  The floor guards a scaled value of
    # zero, not a small likelihood that the rescaling represents.
    tree, aln = random_case(tmp_path, 200, 400, "AA", seed=200)
    from hifuku.constants import _SITE_L_FLOOR
    assert cpu_patterns(tree, aln, lg()).min() < math.log(_SITE_L_FLOOR)
    _assert_patterns_agree(tree, aln, lg())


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


def test_transition_matrices_too_large_for_the_device_are_refused(tmp_path, monkeypatch):
    import hifuku.wgsl.likelihood as likelihood
    tree, aln = random_case(tmp_path, 24, 10, "DNA", seed=9)
    # One pattern's partials (352 bytes) fit, and the 47 matrices (3008 bytes) do not.
    monkeypatch.setattr(likelihood, "storage_limit", lambda: 1000)
    with pytest.raises(ValueError, match="transition matrices"):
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


def _skip_unfused(arithmetic):
    from hifuku.wgsl.device import fused_fma
    if arithmetic.two_prod == "fma" and not fused_fma():
        pytest.skip("this device does not fuse fma")


def _fixed_sites(n, seed):
    from hifuku.wgsl.likelihood import _random_sites
    return _random_sites(n, seed)


def _assert_product_agrees(sites, weights, arithmetic):
    from hifuku.wgsl.likelihood import host_log_product, normalized_sites, weighted_log_product
    norm = normalized_sites(sites)
    magnitudes = np.abs(np.log(norm[:, 0].astype(np.float64))
                        + norm[:, 1].astype(np.float64) * math.log(2.0))
    got = weighted_log_product(sites, weights, arithmetic)
    want = host_log_product(sites, weights)
    bound = weighted_product_log_error(weights, magnitudes, WGSL_WORKGROUP_SIZE)
    assert abs(got - want) <= bound, (got, want, bound)


@pytest.mark.parametrize("arithmetic", ARITHMETICS, ids=str)
@pytest.mark.parametrize("n", [1, 65, 1000])
def test_the_product_matches_the_host_sum(arithmetic, n):
    _skip_unfused(arithmetic)
    sites, weights = _fixed_sites(n, seed=n)
    _assert_product_agrees(sites, weights, arithmetic)


@pytest.mark.parametrize("arithmetic", ARITHMETICS, ids=str)
def test_weight_zero_contributes_nothing(arithmetic):
    _skip_unfused(arithmetic)
    from hifuku.wgsl.likelihood import weighted_log_product
    sites = np.array([[0.75, -3.0], [0.6, -9.0]], dtype=np.float32)
    weights = np.array([0, 0], dtype=np.uint32)
    assert weighted_log_product(sites, weights, arithmetic) == 0.0


@pytest.mark.parametrize("arithmetic", ARITHMETICS, ids=str)
def test_a_weight_zero_among_weighted_sites_changes_nothing(arithmetic):
    _skip_unfused(arithmetic)
    from hifuku.wgsl.likelihood import weighted_log_product
    sites, weights = _fixed_sites(65, seed=7)
    weights = np.maximum(weights, 1)
    alone = weighted_log_product(sites, weights, arithmetic)
    padded = np.concatenate([sites, np.array([[0.6, -9.0]], dtype=np.float32)])
    zero = np.concatenate([weights, np.array([0], dtype=np.uint32)])
    assert weighted_log_product(padded, zero, arithmetic) == alone


def test_the_product_splits_its_dispatch_at_the_workgroup_limit(monkeypatch):
    import hifuku.wgsl.likelihood as likelihood
    sites, weights = _fixed_sites(300, seed=300)
    whole = likelihood.weighted_log_product(sites, weights, ARITHMETICS[-1])
    dispatched = []
    real_run_kernel = likelihood.run_kernel

    def recording(code, inputs, out_nbytes, workgroups, *args, **kwargs):
        dispatched.append(workgroups)
        return real_run_kernel(code, inputs, out_nbytes, workgroups, *args, **kwargs)

    monkeypatch.setattr(likelihood, "run_kernel", recording)
    monkeypatch.setattr(likelihood, "workgroup_limit", lambda: 2)
    split = likelihood.weighted_log_product(sites, weights, ARITHMETICS[-1])
    assert max(dispatched) <= 2 and sum(dispatched) == 5
    assert split == whole


def test_the_bound_is_far_below_float32_rounding():
    # A product whose error-free transformations fail errs by about u per
    # product, so by about u * sum(w) in the log.  The float-float part of the
    # bound must lie far below that, and the whole bound, host part included,
    # below it by a wide margin, or the self-test could not tell them apart.
    weights = np.full(1000, 1000, dtype=np.uint32)
    broken = 2.0 ** -24 * float(weights.sum())
    assert weighted_product_log_error(weights, np.zeros(1000), 64) < 1e-4 * broken
    assert weighted_product_log_error(weights, np.full(1000, 30.0), 64) < 1e-3 * broken


def test_an_exponent_that_could_overflow_is_refused():
    from hifuku.wgsl.likelihood import weighted_log_product
    # Above the floor, so the guard, not the floor, decides: 901 * 2 * 2^20 > 2^30.
    sites = np.array([[0.75, -900.0]], dtype=np.float32)
    weights = np.array([2 ** 20], dtype=np.uint32)
    with pytest.raises(ValueError, match="weight 1048576 times its exponent"):
        weighted_log_product(sites, weights, ARITHMETICS[-1])


def test_a_tree_whose_exponent_could_lose_precision_is_refused(tmp_path, monkeypatch):
    import hifuku.wgsl.likelihood as likelihood
    tree, aln = random_case(tmp_path, 24, 10, "DNA", seed=9)
    # The exponent travels to the host as an f32.  With the limit lowered,
    # this tree's largest possible exponent no longer fits.
    monkeypatch.setattr(likelihood, "WGSL_EXPONENT_TRANSFER_LIMIT", 1000)
    with pytest.raises(ValueError, match="exponent"):
        likelihood.site_values(tree, aln, jc69())


@pytest.mark.parametrize("name", MODELS)
def test_the_total_agrees_with_the_cpu_engine(tmp_path, name):
    from hifuku.pruning import log_likelihood as cpu_total
    from hifuku.wgsl.likelihood import log_likelihood
    make, seq_type = MODELS[name]
    model = make()
    tree, aln = random_case(tmp_path, 48, 500, seq_type, seed=21)
    got = log_likelihood(tree, aln, model, arithmetic=ARITHMETICS[-1])
    want = cpu_total(tree, aln, model)
    patterns = cpu_patterns(tree, aln, model)
    kind = _kind()
    per = [2 * pruning_log_error(tree.n_leaves, model.n_states, kind, abs(x)) for x in patterns]
    weights = aln.weights.astype(np.float64)
    bound = (float(np.dot(weights, per))
             + weighted_product_log_error(aln.weights.astype(np.uint32), np.abs(patterns),
                                          WGSL_WORKGROUP_SIZE)
             + _gamma(len(patterns) + 1, UNIT_ROUNDOFF["float64"])
             * float(np.dot(weights, np.abs(patterns))))
    assert abs(got - want) <= bound, (got, want, bound)


def test_the_total_keeps_site_likelihoods_below_the_floor(tmp_path):
    from hifuku.pruning import log_likelihood as cpu_total
    from hifuku.wgsl.likelihood import log_likelihood
    tree, aln = random_case(tmp_path, 200, 400, "AA", seed=200)
    got = log_likelihood(tree, aln, lg(), arithmetic=ARITHMETICS[-1])
    want = cpu_total(tree, aln, lg())
    patterns = cpu_patterns(tree, aln, lg())
    per = [2 * pruning_log_error(tree.n_leaves, 20, _kind(), abs(x)) for x in patterns]
    bound = (float(np.dot(aln.weights, per))
             + weighted_product_log_error(aln.weights.astype(np.uint32), np.abs(patterns),
                                          WGSL_WORKGROUP_SIZE)
             + _gamma(len(patterns) + 1, UNIT_ROUNDOFF["float64"])
             * float(np.dot(aln.weights, np.abs(patterns))))
    assert abs(got - want) <= bound, (got, want, bound)


def test_a_scaled_zero_is_floored_like_the_cpu_engine():
    from hifuku.constants import _SITE_L_FLOOR
    from hifuku.wgsl.likelihood import normalized_sites
    norm = normalized_sites(np.array([[0.0, -40.0], [0.75, -2000.0]], dtype=np.float32))
    values = np.log(norm[:, 0].astype(np.float64)) + norm[:, 1] * math.log(2.0)
    assert values[0] == pytest.approx(math.log(_SITE_L_FLOOR) - 40.0 * math.log(2.0))
    assert values[1] == pytest.approx(math.log(0.75) - 2000.0 * math.log(2.0))


def test_total_is_finite_with_a_zero_likelihood_pattern(tmp_path):
    from hifuku.alignment import load_alignment
    from hifuku.taxa import TaxonTable
    from hifuku.tree_io import read_tree
    from hifuku.wgsl.likelihood import log_likelihood
    fasta = tmp_path / "z.fasta"
    fasta.write_text(">A\nAC\n>B\nCC\n>C\nAC\n")
    table = TaxonTable()
    tree = read_tree("((A:0.0,B:0.0):0.0,C:0.1)", table, from_string=True)
    total = log_likelihood(tree, load_alignment(str(fasta), table), jc69(),
                           arithmetic=ARITHMETICS[-1])
    assert math.isfinite(total)
