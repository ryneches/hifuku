"""Each walker's fitness on a WebGPU device, against the CUDA and CPU engines."""
import math

import numpy as np
import pytest

from hifuku.alignment import load_alignment
from hifuku.gpu_walk import _canon_leaf_names, _relabel_to, canonical_flat, flatten_host
from hifuku.precision import walker_fitness_error
from hifuku.pruning import _leaf_rows, pattern_log_likelihoods
from hifuku.synthetic_trees import random_newick
from hifuku.taxa import TaxonTable
from hifuku.tree_io import read_tree
from tests.likelihood_cases import AA_SYMBOLS, DNA_SYMBOLS
from tests.test_wgsl_pmat import ALL_MODELS, SEQ_TYPES, _relative_bound
from tests.wgsl_support import needs_device

pytestmark = needs_device

try:
    from numba import cuda
    _CUDA = cuda.is_available()
except Exception:  # noqa: BLE001 - any failure to load CUDA means no CUDA
    _CUDA = False


def _case(tmp_path, name, n_taxa, n_sites, n_walkers, seed=0, lengths=(0.01, 0.9),
          columns=None):
    """Walker trees on one taxon table, their alignment, and the model."""
    rng = np.random.default_rng(seed)
    symbols = DNA_SYMBOLS if SEQ_TYPES[name] == "DNA" else AA_SYMBOLS
    if columns is None:
        rows = ["".join(rng.choice(list(symbols), n_sites)) for _ in range(n_taxa)]
    else:
        rows = ["".join(column[i] for column in columns) for i in range(n_taxa)]
    fasta = tmp_path / f"walkers{seed}.fasta"
    fasta.write_text("".join(f">t{i}\n{row}\n" for i, row in enumerate(rows)))
    table = TaxonTable()
    trees = [read_tree(random_newick(n_taxa, seed + 100 + k, lengths), table, from_string=True)
             for k in range(n_walkers)]
    return trees, load_alignment(str(fasta), table), ALL_MODELS[name](), table


def _walkers(trees, alignment, model, table):
    """The trees relabeled to one leaf order, as flat states, and the leaf rows."""
    canon = _canon_leaf_names(trees[0], table)
    ctrees = [_relabel_to(t, canon, table) for t in trees]
    states = np.stack([canonical_flat(flatten_host(t.parent, t.left_child, t.right_child,
                                                   t.edge_len, t.n_nodes),
                                      t.n_nodes, t.n_leaves) for t in ctrees])
    return ctrees, states, _leaf_rows(ctrees[0], alignment, model)


def _shift(tree, alignment, model):
    """The shift of the total log-likelihood from the two engines' matrices.

    Each site moves by at most 2N log(1/(1 - r)), with r the relative entry
    bound (the expm1 derivation, item 13), and the total by the sum of the
    weights times that.
    """
    from hifuku.wgsl.likelihood import transition_matrices
    edges = tree.edge_len[:tree.n_nodes - 1].astype(np.float32)
    r = _relative_bound(model, edges, transition_matrices(tree, model)[:-1])
    return float(np.sum(alignment.weights)) * 2 * (tree.n_leaves - 1) * -math.log1p(-r)


def _bound(tree, alignment, model):
    from tests.test_wgsl_likelihood import _kind
    magnitudes = np.abs(pattern_log_likelihoods(tree, alignment, model))
    return walker_fitness_error(tree.n_leaves, model.n_states, _kind(),
                                alignment.weights, magnitudes, 64,
                                _shift(tree, alignment, model))


def _cpu_total(tree, alignment, model):
    return float(np.dot(alignment.weights, pattern_log_likelihoods(tree, alignment, model)))


@pytest.mark.skipif(not _CUDA, reason="needs a CUDA device")
@pytest.mark.parametrize("n_taxa", [8, 32, 128])
@pytest.mark.parametrize("name", list(ALL_MODELS))
def test_fitness_agrees_with_cuda(tmp_path, name, n_taxa):
    from hifuku.anchor_triangle import AnchorTriangle
    from hifuku.gpu_walk import evaluate_gpu
    from hifuku.wgsl.walker import walker_fitness
    trees, aln, model, table = _case(tmp_path, name, n_taxa, 400, 16 + 3, seed=n_taxa)
    walkers, anchors = trees[:16], trees[16:]
    triangle = AnchorTriangle.from_anchors(*anchors)
    want, _ = evaluate_gpu(walkers, *anchors, aln, model, triangle, table)
    ctrees, states, rows = _walkers(walkers, aln, model, table)
    got = walker_fitness(states, rows, aln, model).fitness
    for tree, a, b in zip(ctrees, got, want):
        bound = _bound(tree, aln, model)
        assert abs(float(a) - float(b)) <= bound, (float(a), float(b), bound)


@pytest.mark.parametrize("n_taxa", [4, 32, 128])
@pytest.mark.parametrize("name", list(ALL_MODELS))
def test_log_likelihood_agrees_with_the_cpu_engine(tmp_path, name, n_taxa):
    from hifuku.wgsl.walker import walker_fitness
    trees, aln, model, table = _case(tmp_path, name, n_taxa, 400, 8, seed=n_taxa + 1)
    ctrees, states, rows = _walkers(trees, aln, model, table)
    result = walker_fitness(states, rows, aln, model)
    for k, tree in enumerate(ctrees):
        want = _cpu_total(tree, aln, model)
        bound = _bound(tree, aln, model)
        assert abs(result.log_likelihood[k] - want) <= bound
        assert abs(float(result.fitness[k]) - want) <= bound


@pytest.mark.parametrize("n_patterns", [1, 63, 64, 65, 400])
def test_pattern_counts_around_the_workgroup(tmp_path, n_patterns):
    from hifuku.wgsl.walker import walker_fitness
    trees, aln, model, table = _case(tmp_path, "jc69", 32, n_patterns, 4, seed=5)
    assert aln.patterns.shape[1] == n_patterns
    ctrees, states, rows = _walkers(trees, aln, model, table)
    result = walker_fitness(states, rows, aln, model)
    for k, tree in enumerate(ctrees):
        assert abs(result.log_likelihood[k] - _cpu_total(tree, aln, model)) <= _bound(
            tree, aln, model)


def _same_matrices(tree, model):
    """The float-float matrices of ``tree``, indexed by its own nodes."""
    from hifuku.wgsl.pmat import transition_matrices_ff
    P = np.zeros((tree.n_nodes, model.n_states, model.n_states), dtype=np.float32)
    P[:-1] = transition_matrices_ff(model, np.nan_to_num(tree.edge_len[:-1]).astype(np.float32))
    return P


@pytest.mark.parametrize("name", list(ALL_MODELS))
def test_the_product_agrees_with_an_exact_product_of_the_same_sites(tmp_path, name):
    # The per-pattern kernel gives the same site values for the same matrices,
    # so the device product differs from their exact weighted product only by
    # the float-float rounding that walker_product_log_error bounds.
    import mpmath
    from hifuku.precision import walker_product_log_error
    from hifuku.wgsl.likelihood import site_values
    from hifuku.wgsl.walker import walker_fitness
    mpmath.mp.prec = 200
    trees, aln, model, table = _case(tmp_path, name, 32, 400, 4, seed=13)
    ctrees, states, rows = _walkers(trees, aln, model, table)
    result = walker_fitness(states, rows, aln, model)
    bound = walker_product_log_error(aln.weights, 64)
    ln2 = mpmath.log(2)
    for k, tree in enumerate(ctrees):
        sites = site_values(tree, aln, model, p_matrices=_same_matrices(tree, model))
        exact = mpmath.fsum(int(w) * (mpmath.log(mpmath.mpf(float(L))) + int(E) * ln2)
                            for (L, E), w in zip(sites, aln.weights))
        hi, lo = (mpmath.mpf(float(x)) for x in result.product[k])
        got = mpmath.log(hi + lo) + int(result.exponent[k]) * ln2
        assert abs(got - exact) <= bound, (k, float(got - exact), bound)


def test_a_site_of_likelihood_zero_takes_the_floor(tmp_path):
    # Two leaves joined by edges of length zero see the identity matrix, so a
    # column in which they differ has site likelihood zero.  The device takes
    # the floor of the scaled value, as the host does for the per-pattern kernel.
    # The long edges of the other pair make their node's scale exponent nonzero,
    # so the floor must carry that exponent.
    from hifuku.wgsl.likelihood import pattern_log_likelihoods as wgsl_patterns
    from hifuku.wgsl.likelihood import site_values
    from hifuku.wgsl.walker import walker_fitness
    table = TaxonTable()
    tree = read_tree("((t0:0,t1:0):0.1,(t2:3,t3:3):0.1);", table, from_string=True)
    fasta = tmp_path / "zero.fasta"
    fasta.write_text(">t0\nAC\n>t1\nGC\n>t2\nAC\n>t3\nAC\n")
    aln = load_alignment(str(fasta), table)
    model = ALL_MODELS["jc69"]()
    ctrees, states, rows = _walkers([tree], aln, model, table)
    result = walker_fitness(states, rows, aln, model)
    assert np.all(np.isfinite(result.fitness))
    t = ctrees[0]
    P = _same_matrices(t, model)
    sites = site_values(t, aln, model, p_matrices=P)
    assert sites[0, 0] == 0.0 and sites[0, 1] != 0.0     # the zero site is scaled
    want = float(np.dot(aln.weights, wgsl_patterns(t, aln, model, p_matrices=P)))
    assert result.log_likelihood[0] == pytest.approx(want, abs=1e-6)


def test_a_total_exponent_past_the_transfer_limit_raises(tmp_path, monkeypatch):
    # E ln 2 needs E exact as a float32; a larger total exponent is refused.
    import hifuku.wgsl.walker as walker
    trees, aln, model, table = _case(tmp_path, "jc69", 32, 400, 2, seed=9)
    _ctrees, states, rows = _walkers(trees, aln, model, table)
    monkeypatch.setattr(walker, "WGSL_EXPONENT_TRANSFER_LIMIT", 64)
    with pytest.raises(ValueError, match="walker 0"):
        walker.walker_fitness(states, rows, aln, model)


def test_an_exponent_past_the_limit_raises(tmp_path, monkeypatch):
    import hifuku.wgsl.walker as walker
    trees, aln, model, table = _case(tmp_path, "jc69", 32, 400, 2, seed=9)
    _ctrees, states, rows = _walkers(trees, aln, model, table)
    monkeypatch.setattr(walker, "WGSL_PRODUCT_EXPONENT_LIMIT", 64)
    with pytest.raises(ValueError, match="walker 0"):
        walker.walker_fitness(states, rows, aln, model)


def test_walkers_beyond_one_dispatch(tmp_path, monkeypatch):
    import hifuku.wgsl.walker as walker
    trees, aln, model, table = _case(tmp_path, "gtr", 16, 200, 5, seed=11)
    _ctrees, states, rows = _walkers(trees, aln, model, table)
    whole = walker.walker_fitness(states, rows, aln, model)
    monkeypatch.setattr(walker, "workgroup_limit", lambda: 1)
    parts = walker.walker_fitness(states, rows, aln, model)
    assert np.array_equal(parts.fitness, whole.fitness)
    assert np.array_equal(parts.exponent, whole.exponent)


def _partials_per_walker(n_taxa, n_states, n_patterns):
    """The bytes of one walker's partials: n_taxa - 2 non-root internal nodes."""
    return (n_taxa - 2) * n_states * n_patterns * 4


def test_walkers_beyond_one_binding(tmp_path, monkeypatch):
    # The partials of two walkers fill the binding, so five walkers take three
    # peel dispatches, and give the values of one dispatch.
    import hifuku.wgsl.walker as walker
    from hifuku.wgsl.device import profiling
    trees, aln, model, table = _case(tmp_path, "gtr", 16, 200, 5, seed=11)
    _ctrees, states, rows = _walkers(trees, aln, model, table)
    whole = walker.walker_fitness(states, rows, aln, model)
    per_walker = _partials_per_walker(16, 4, aln.patterns.shape[1])
    monkeypatch.setattr(walker, "storage_limit", lambda: 2 * per_walker)
    with profiling() as records:
        parts = walker.walker_fitness(states, rows, aln, model)
    assert sum(r.name == "walker peel" for r in records) == 3
    assert np.array_equal(parts.fitness, whole.fitness)
    assert np.array_equal(parts.exponent, whole.exponent)


def test_a_walker_beyond_one_binding_is_refused(tmp_path, monkeypatch):
    import hifuku.wgsl.walker as walker
    trees, aln, model, table = _case(tmp_path, "gtr", 16, 200, 2, seed=11)
    _ctrees, states, rows = _walkers(trees, aln, model, table)
    per_walker = _partials_per_walker(16, 4, aln.patterns.shape[1])
    monkeypatch.setattr(walker, "storage_limit", lambda: per_walker - 4)
    with pytest.raises(ValueError, match="storage limit"):
        walker.walker_fitness(states, rows, aln, model)
