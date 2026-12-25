"""Each walker's fitness on a WebGPU device, against the CUDA and CPU engines."""
import math

import numpy as np
import pytest

from hifuku.alignment import load_alignment
from hifuku.walk_state import canon_leaf_names, canonical_flat, flatten_host, relabel_to
from hifuku.precision import walker_fitness_error
from hifuku.pruning import _leaf_rows, pattern_log_likelihoods
from hifuku.synthetic_trees import random_newick
from hifuku.taxa import TaxonTable
from hifuku.tree_io import read_tree
from tests.likelihood_cases import AA_SYMBOLS, DNA_SYMBOLS
from tests.test_wgsl_pmat import ALL_MODELS, SEQ_TYPES, _relative_bound
from tests.wgsl_support import ONE_MODEL_PER_STATE_COUNT, model_params, needs_device

pytestmark = [needs_device, pytest.mark.usefixtures("each_arithmetic")]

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
    canon = canon_leaf_names(trees[0], table)
    ctrees = [relabel_to(t, canon, table) for t in trees]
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


def _cuda_kind():
    """The coarser of the CUDA and WGSL engines' recorded logL precision."""
    from hifuku.gpu_backend import CudaBackend
    from hifuku.precision import coarser
    from hifuku.wgsl.likelihood import PRECISION
    return coarser(CudaBackend().caps.precision["logL"], PRECISION["logL"])


def _bound(tree, alignment, model, kind=None):
    """The fitness bound against the CPU engine, or against ``kind``'s engine."""
    from tests.test_wgsl_likelihood import _kind
    magnitudes = np.abs(pattern_log_likelihoods(tree, alignment, model))
    return walker_fitness_error(tree.n_leaves, model.n_states, kind or _kind(),
                                alignment.weights, magnitudes, 64,
                                _shift(tree, alignment, model))


def _cpu_total(tree, alignment, model):
    return float(np.dot(alignment.weights, pattern_log_likelihoods(tree, alignment, model)))


def model_size_walkers(sizes, walkers, deep_walkers):
    """Test parameters (model, taxa, walkers): each model at each taxon count.

    The 128-taxon LG case runs ``deep_walkers`` walkers.  The walkers are
    independent, so fewer of them reach the same deep protein peel; the
    same case with ``walkers`` walkers is in the group wgsl_full.  So are
    the models that are not in ONE_MODEL_PER_STATE_COUNT.
    """
    params = []
    for name in ALL_MODELS:
        marks = () if name in ONE_MODEL_PER_STATE_COUNT else pytest.mark.wgsl_full
        for n_taxa in sizes:
            if (name, n_taxa) == ("lg", 128):
                params.append(pytest.param(name, n_taxa, deep_walkers, id=f"{name}-{n_taxa}"))
                params.append(pytest.param(name, n_taxa, walkers, id=f"{name}-{n_taxa}-full",
                                           marks=pytest.mark.wgsl_full))
            else:
                params.append(pytest.param(name, n_taxa, walkers, id=f"{name}-{n_taxa}",
                                           marks=marks))
    return params


def _against_cuda():
    """Test parameters (model, taxa).  One DNA and one protein case at 32
    taxa run by default; the others are in the group engines_agree, since
    test_log_likelihood_agrees_with_the_cpu_engine checks every case against
    the CPU engine, with a bound of the same form."""
    return [pytest.param(name, n_taxa, id=f"{name}-{n_taxa}",
                         marks=() if n_taxa == 32 and name in ONE_MODEL_PER_STATE_COUNT
                         else pytest.mark.engines_agree)
            for name in ALL_MODELS for n_taxa in (8, 32, 128)]


@pytest.mark.skipif(not _CUDA, reason="needs a CUDA device")
@pytest.mark.parametrize(("name", "n_taxa"), _against_cuda())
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
    kind = _cuda_kind()
    for tree, a, b in zip(ctrees, got, want):
        bound = _bound(tree, aln, model, kind)
        assert abs(float(a) - float(b)) <= bound, (float(a), float(b), bound)


@pytest.mark.parametrize(("name", "n_taxa", "n_walkers"),
                         model_size_walkers([4, 32, 128], walkers=8, deep_walkers=2))
def test_log_likelihood_agrees_with_the_cpu_engine(tmp_path, name, n_taxa, n_walkers):
    from hifuku.wgsl.walker import walker_fitness
    trees, aln, model, table = _case(tmp_path, name, n_taxa, 400, n_walkers, seed=n_taxa + 1)
    ctrees, states, rows = _walkers(trees, aln, model, table)
    result = walker_fitness(states, rows, aln, model)
    assert len(result.fitness) == len(ctrees) == n_walkers
    for k, tree in enumerate(ctrees):
        want = _cpu_total(tree, aln, model)
        bound = _bound(tree, aln, model)
        assert abs(result.log_likelihood[k] - want) <= bound
        assert abs(float(result.fitness[k]) - want) <= bound


def test_the_fitness_does_not_depend_on_node_numbering(tmp_path):
    # A walk leaves internal node indices wherever its moves put them.
    from hifuku.wgsl.walker import walker_fitness
    from tests.test_wgsl_traversal import _shuffled
    trees, aln, model, table = _case(tmp_path, "lg", 32, 200, 6, seed=17)
    _ctrees, states, rows = _walkers(trees, aln, model, table)
    canonical = walker_fitness(states, rows, aln, model)
    shuffled = walker_fitness(_shuffled(states, 32, seed=5), rows, aln, model)
    assert np.array_equal(shuffled.fitness, canonical.fitness)
    assert np.array_equal(shuffled.product, canonical.product)


def test_no_walkers_give_empty_results(tmp_path):
    from hifuku.wgsl.walker import walker_fitness, walker_orders
    trees, aln, model, table = _case(tmp_path, "jc69", 8, 50, 1, seed=19)
    _ctrees, states, rows = _walkers(trees, aln, model, table)
    assert walker_orders(states[:0], 8).shape == (0, 7, 3)
    result = walker_fitness(states[:0], rows, aln, model)
    assert result.fitness.shape == (0,) and result.product.shape == (0, 2)


def test_leaf_rows_of_the_wrong_length_are_refused(tmp_path):
    from hifuku.wgsl.walker import walker_fitness
    trees, aln, model, table = _case(tmp_path, "jc69", 8, 50, 1, seed=19)
    _ctrees, states, rows = _walkers(trees, aln, model, table)
    with pytest.raises(ValueError, match="leaf_rows"):
        walker_fitness(states, rows[:-1], aln, model)


def test_the_peel_leaves_storage_bindings_free():
    # A browser allows 8 storage buffers per stage.  The peel reads its tips,
    # weights and frequencies from one packed buffer and keeps its node flags
    # and subtree exponents in one more, so it declares six, and it uses no
    # float-float arithmetic, so it binds no runtime zero.  The product kernel
    # declares three, and the float-float library at most one more.
    from hifuku.wgsl.arithmetic import ARITHMETICS
    from hifuku.wgsl.walker import peel_source, product_source
    assert peel_source(8, 15, 50, 4).count("var<storage") == 6
    for arithmetic in ARITHMETICS:
        assert product_source(8, 50, 4, arithmetic).count("var<storage") <= 4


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


@pytest.mark.parametrize("name", model_params(ALL_MODELS))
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


FITNESS_KERNEL = """
@group(0) @binding(0) var<storage, read> inputs: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read_write> out: array<vec2<u32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    ff_prelude();
    if (gid.x < arrayLength(&inputs)) {
        let h = bitcast<f32>(inputs[gid.x].x);
        let e = bitcast<i32>(inputs[gid.x].y);
        out[gid.x] = vec2<u32>(bitcast<u32>(fitness_of(h, e)), select(0u, 1u, past_limit(e)));
    }
}
"""


def _run_fitness(h, e):
    from hifuku.wgsl.device import run_kernel
    from hifuku.wgsl.likelihood import choose_arithmetic
    from hifuku.wgsl.walker import fitness_source
    arithmetic = choose_arithmetic()
    inputs = np.stack([np.asarray(h, np.float32).view(np.uint32),
                       np.asarray(e, np.int32).view(np.uint32)], axis=1)
    raw = run_kernel(fitness_source(arithmetic) + FITNESS_KERNEL, [inputs], 8 * len(inputs),
                     -(-len(inputs) // 64), arithmetic)
    out = np.frombuffer(raw, dtype=np.uint32).reshape(-1, 2)
    return out[:, 0].view(np.float32), out[:, 1].astype(bool)


def test_the_fitness_holds_its_bound_for_every_exponent_below_the_limit():
    # E ln 2 is formed from two parts of E that float32 holds exactly, so an
    # exponent past 2^24 keeps the bound of fitness_log_error.
    import mpmath
    from hifuku.constants import WGSL_PRODUCT_EXPONENT_LIMIT
    from hifuku.precision import fitness_log_error
    mpmath.mp.prec = 200
    rng = np.random.default_rng(3)
    limit = WGSL_PRODUCT_EXPONENT_LIMIT
    exponents = np.array([0, 1, -1, 4095, -4096, 2**24 + 1, -(2**24 + 3), 2**25 + 7,
                          -(2**29 + 12345), limit, -limit] + list(rng.integers(-limit, limit, 200)),
                         dtype=np.int64)
    h = rng.uniform(0.5, 1.0, len(exponents)).astype(np.float32)
    fitness, _ = _run_fitness(h, exponents)
    for hk, ek, fk in zip(h, exponents, fitness):
        exact = mpmath.log(mpmath.mpf(float(hk))) + int(ek) * mpmath.log(2)
        bound = (fitness_log_error(abs(int(ek)) * math.log(2.0))
                 + float(np.spacing(np.float32(abs(float(exact))))) / 2)
        assert abs(mpmath.mpf(float(fk)) - exact) <= bound, (float(hk), int(ek), float(fk))


def test_the_exponent_flag_covers_the_most_negative_integer():
    # abs() of the most negative i32 is itself in WGSL, so the flag compares
    # with both signs of the limit.
    from hifuku.constants import WGSL_PRODUCT_EXPONENT_LIMIT as limit
    e = [-2**31, -limit - 1, -limit, 0, limit, limit + 1, 2**31 - 1]
    _, flags = _run_fitness(np.full(len(e), 0.75), e)
    assert flags.tolist() == [True, True, False, False, False, True, True]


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
    # A limit of one walker's peel workgroups: one walker per dispatch.
    monkeypatch.setattr(walker, "workgroup_limit", lambda: walker.peel_blocks(200))
    parts = walker.walker_fitness(states, rows, aln, model)
    assert np.array_equal(parts.fitness, whole.fitness)
    assert np.array_equal(parts.exponent, whole.exponent)


def test_a_walker_past_the_workgroup_limit_is_refused(tmp_path, monkeypatch):
    # The peel of one walker takes one workgroup per block of 64 patterns, so
    # 200 patterns need 4, and a limit of 3 cannot hold one walker.
    import hifuku.wgsl.walker as walker
    trees, aln, model, table = _case(tmp_path, "gtr", 16, 200, 2, seed=11)
    _ctrees, states, rows = _walkers(trees, aln, model, table)
    monkeypatch.setattr(walker, "workgroup_limit", lambda: 3)
    with pytest.raises(ValueError, match="workgroups"):
        walker.walker_fitness(states, rows, aln, model)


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
