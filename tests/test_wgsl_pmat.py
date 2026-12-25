"""Transition matrices rebuilt on a WebGPU device in float-float, within derived bounds."""
import math

import numpy as np
import pytest

from hifuku.precision import (FLOAT32_MIN_NORMAL, form_difference, pruning_log_error,
                              transition_matrix_error)
from hifuku.substitution import wag
from hifuku.wgsl.arithmetic import ARITHMETICS
from tests.likelihood_cases import MODELS, random_case
from tests.wgsl_support import needs_device, skip_unsupported

pytestmark = needs_device

try:
    from numba import cuda
    _CUDA = cuda.is_available()
except Exception:  # noqa: BLE001 - any failure to load CUDA means no CUDA
    _CUDA = False

#: Every model the tests run, with JC69, a GTR and two protein models.
ALL_MODELS = {name: make for name, (make, _) in MODELS.items()} | {"wag": wag}

#: 61 lengths from 1e-6 to 50, and zero, as the engines hold them.
LENGTHS = np.concatenate([[0.0], np.logspace(-6, math.log10(50), 61)]).astype(np.float32)

#: A float32 value a device flushes to zero is below this.
_FLUSH = FLOAT32_MIN_NORMAL


def _terms(model, t):
    """The sums of the absolute values of the terms of each entry, in float64.

    Returns ``(T, C, T_exp)`` for the expm1 form, its coefficients, and the
    exp form, each ``(S, S)``.
    """
    lam = model.eigvals * float(t)
    R = model.inv_sqrt_pi[:, None] * model.sqrt_pi[None, :]
    UU = np.abs(model.U[:, None, :] * model.U[None, :, :])        # (S, S, l)
    return (R * (UU @ np.abs(np.expm1(lam))), R * UU.sum(axis=2),
            R * (UU @ np.exp(lam)))


def _bound(model, t, got, want):
    """The allowed distance between this engine's entries and the exp form's."""
    T, C, T_exp = _terms(model, t)
    S = model.n_states
    ff = np.vectorize(lambda a, c: transition_matrix_error(a, "float-float", S, c))(T, C)
    f64 = np.vectorize(lambda a, c: transition_matrix_error(a, "float64", S, c))(T_exp, C)
    half_ulp = lambda x: np.spacing(np.abs(x).astype(np.float32)).astype(np.float64) / 2
    return ff + f64 + form_difference(model) + half_ulp(got) + half_ulp(want) + _FLUSH


if _CUDA:
    from hifuku.gpu_walk import _recompute_p_mat_device

    @cuda.jit
    def _rebuild_kernel(edge_len, P, U, eigvals, inv_sqrt_pi, sqrt_pi, n_states):
        k = cuda.grid(1)
        if k < edge_len.shape[1]:
            _recompute_p_mat_device(0, k, edge_len, P, U, eigvals,
                                    inv_sqrt_pi, sqrt_pi, n_states)


def _cuda_matrices(model, lengths):
    """The CUDA engine's rebuild of the matrix of each length."""
    S, B = model.n_states, len(lengths)
    P = cuda.device_array((1, B, S, S), dtype=np.float32)
    _rebuild_kernel[-(-B // 64), 64](cuda.to_device(lengths.reshape(1, B)), P,
                                     cuda.to_device(model.U), cuda.to_device(model.eigvals),
                                     cuda.to_device(model.inv_sqrt_pi),
                                     cuda.to_device(model.sqrt_pi), S)
    return P.copy_to_host()[0]


def _assert_within(model, lengths, got, want):
    for b, t in enumerate(lengths):
        bound = _bound(model, t, got[b], want[b])
        excess = np.abs(got[b].astype(np.float64) - want[b]) - bound
        worst = np.unravel_index(np.argmax(excess), excess.shape)
        assert excess[worst] <= 0, (float(t), worst, float(got[b][worst]),
                                    float(want[b][worst]), float(bound[worst]))


@pytest.mark.skipif(not _CUDA, reason="needs a CUDA device")
@pytest.mark.parametrize("name", ALL_MODELS)
def test_entries_agree_with_the_cuda_engine(name):
    from hifuku.wgsl.pmat import transition_matrices_ff
    model = ALL_MODELS[name]()
    got = transition_matrices_ff(model, LENGTHS)
    want = _cuda_matrices(model, LENGTHS)
    _assert_within(model, LENGTHS, got, want)


@pytest.mark.parametrize("arithmetic", ARITHMETICS, ids=str)
@pytest.mark.parametrize("name", ALL_MODELS)
def test_entries_agree_with_float64_on_the_host(name, arithmetic):
    from hifuku.wgsl.pmat import transition_matrices_ff
    skip_unsupported(arithmetic)
    model = ALL_MODELS[name]()
    got = transition_matrices_ff(model, LENGTHS, arithmetic)
    want = np.stack([model.p_t(float(t)) for t in LENGTHS])
    _assert_within(model, LENGTHS, got, want)


@pytest.mark.usefixtures("each_arithmetic")
@pytest.mark.parametrize("name", ALL_MODELS)
def test_a_zero_length_branch_gives_the_identity(name):
    from hifuku.wgsl.pmat import transition_matrices_ff
    model = ALL_MODELS[name]()
    got = transition_matrices_ff(model, np.zeros(3, dtype=np.float32))
    assert np.array_equal(got, np.broadcast_to(np.eye(model.n_states, dtype=np.float32),
                                               got.shape))


@pytest.mark.usefixtures("each_arithmetic")
def test_matrices_beyond_one_dispatch_are_all_rebuilt(monkeypatch):
    # A dispatch holds at most workgroup_limit() groups, one per matrix; a
    # smaller limit forces several dispatches on few matrices.
    import hifuku.wgsl.pmat as pmat
    from hifuku.substitution import jc69
    model = jc69()
    monkeypatch.setattr(pmat, "workgroup_limit", lambda: 7)
    got = pmat.transition_matrices_ff(model, LENGTHS)
    want = np.stack([model.p_t(float(t)) for t in LENGTHS])
    _assert_within(model, LENGTHS, got, want)


@pytest.mark.usefixtures("each_arithmetic")
def test_a_grid_in_two_dimensions_rebuilds_every_matrix():
    """A walk rebuilds one matrix per edge of every walker, more than one
    dispatch dimension holds; the kernel then takes an (x, y) grid of
    workgroups, of which the last row may run past the matrices."""
    from hifuku.substitution import jc69
    from hifuku.wgsl.likelihood import choose_arithmetic
    from hifuku.wgsl.pmat import _model_buffer, kernel_source, transition_matrices_ff
    from hifuku.wgsl.resident import Resident, Step

    model = jc69()
    arithmetic = choose_arithmetic()
    lengths = np.linspace(0.01, 1.5, 23).astype(np.float32)
    packed = _model_buffer(model)
    r = Resident()
    r.alloc("out", np.float32, (lengths.size * 16,))
    r.run([Step(kernel_source(model, packed, arithmetic), (5, 5),
                (packed.words, lengths, "out"), arithmetic=arithmetic)])
    got = r.read("out", 0, lengths.size * 16).reshape(-1, 4, 4)
    np.testing.assert_array_equal(got, transition_matrices_ff(model, lengths, arithmetic))


#: The sequence type of each model.
SEQ_TYPES = {"jc69": "DNA", "gtr": "DNA", "lg": "AA", "wag": "AA"}


def _relative_bound(model, edges, exp_form):
    """The largest relative distance the entry bounds allow.

    It comes from the derived bounds, not from the rebuilt matrices, so a wrong
    rebuild cannot widen it.  Each entry's bound counts half a float32 unit of
    the rebuilt entry, which is at most one float32 unit of ``exp_form``.
    """
    r = 0.0
    for b, t in enumerate(edges):
        want = exp_form[b]
        # The argument needs every entry positive; on these branches it is.
        assert np.all(want > 0), t
        r = max(r, float(np.max(_bound(model, t, 2 * want, want) / want)))
    return r


def _assert_sites_follow(tree, aln, model, ff, exp_form, r):
    # Each site likelihood is a sum of products with one entry of each of the
    # 2N matrices and nonnegative coefficients.  So if every entry differs by
    # at most r relative, two site likelihoods differ by at most 2N log(1/(1-r))
    # in log, plus the rounding of each run of the kernel.  Derived in
    # docs/theory/algebra/joldes2017tight-higham2002accuracy-expm1.py, item 13.
    from hifuku.wgsl.likelihood import pattern_log_likelihoods
    from tests.test_wgsl_likelihood import _kind
    got = pattern_log_likelihoods(tree, aln, model, p_matrices=ff)
    want = pattern_log_likelihoods(tree, aln, model, p_matrices=exp_form)
    kind, n = _kind(), tree.n_leaves
    shift = 2 * (n - 1) * -math.log1p(-r)
    for p, (a, b) in enumerate(zip(got, want)):
        bound = (pruning_log_error(n, model.n_states, kind, abs(a))
                 + pruning_log_error(n, model.n_states, kind, abs(b)) + shift)
        assert abs(a - b) <= bound, (p, a, b, bound, r)


def _site_case(tmp_path, name, lengths):
    from hifuku.wgsl.likelihood import transition_matrices
    from hifuku.wgsl.pmat import transition_matrices_ff
    model = ALL_MODELS[name]()
    tree, aln = random_case(tmp_path, 48, 400, SEQ_TYPES[name], seed=7, lengths=lengths)
    edges = tree.edge_len[:tree.n_nodes - 1].astype(np.float32)
    ff = np.zeros((tree.n_nodes, model.n_states, model.n_states), dtype=np.float32)
    ff[:-1] = transition_matrices_ff(model, edges)
    exp_form = transition_matrices(tree, model)
    return tree, aln, model, ff, exp_form, _relative_bound(model, edges, exp_form[:-1])


@pytest.mark.parametrize("lengths", [(1e-5, 1e-3), (0.01, 0.9), (1.0, 5.0)], ids=str)
@pytest.mark.parametrize("name", ALL_MODELS)
def test_site_log_likelihoods_follow_the_matrices(tmp_path, name, lengths):
    _assert_sites_follow(*_site_case(tmp_path, name, lengths))


def test_site_log_likelihoods_reject_wrong_matrices(tmp_path):
    # Matrices 5% too large move every site by about 2N log(1.05), far past
    # the shift the derived entry bounds allow.
    tree, aln, model, ff, exp_form, r = _site_case(tmp_path, "jc69", (0.01, 0.9))
    with pytest.raises(AssertionError):
        _assert_sites_follow(tree, aln, model, ff * np.float32(1.05), exp_form, r)
