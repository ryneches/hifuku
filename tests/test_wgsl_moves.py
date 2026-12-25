"""The walk's moves on a WebGPU device, against the CUDA walk step by step."""
import math

import numpy as np
import pytest

from hifuku.walk_state import canonical_flat
from hifuku.params import ArchiveParams
from hifuku.synthetic_trees import ordered_random_newick
from hifuku.tree_io import read_tree
from tests.wgsl_support import needs_device

pytestmark = needs_device

try:
    from numba import cuda
    _CUDA = cuda.is_available()
except Exception:  # noqa: BLE001 - any failure to load CUDA means no CUDA
    _CUDA = False

needs_cuda = pytest.mark.skipif(not _CUDA, reason="needs a CUDA device")

#: The generator words each move kind draws: prune-regraft (move, prune,
#: graft), interchange (move, node, side), slide (move, edge, u1, u2) and scale
#: (move, factor).
WORDS = {0: 3, 1: 3, 2: 4, 3: 2}
#: The flags a step reports.
REFUSED, ROOT_CHILD, ONTO_SIBLING, HALF_FLOOR = 1, 2, 4, 8


def _params(**mix):
    base = {"p_move_spr": 0.0, "p_move_nni": 0.0, "p_move_slide": 0.0, "p_move_scale": 0.0}
    base.update(mix)
    return ArchiveParams(**base)


def _walkers(s, n_walkers, seed, lengths=(0.05, 0.5)):
    rng = np.random.default_rng(seed)
    labels = list(s["r1"].leaf_labels)
    return [read_tree(ordered_random_newick(labels, rng, lengths), s["tt"], from_string=True)
            for _ in range(n_walkers)]


def _both(s, trees, K, params, seed=7):
    from hifuku.gpu_walk import walk_gpu
    from hifuku.substitution import jc69
    from hifuku.wgsl.moves import walk_moves
    from hifuku.wgsl.xoroshiro import initial_states
    start = initial_states(len(trees), seed)
    cuda_walk = walk_gpu(trees, start, K, s["r1"], s["r2"], s["r3"], s["alns"]["A"], jc69(),
                         s["triangle"], s["tt"], params)
    wgsl_walk = walk_moves(cuda_walk.parents, start, K, params)
    return start, cuda_walk, wgsl_walk


def _canonical(states):
    n_nodes = states.shape[-1] // 4
    flat = states.reshape(-1, 4 * n_nodes)
    return np.stack([canonical_flat(row, n_nodes, (n_nodes + 1) // 2)
                     for row in flat]).reshape(states.shape)


@needs_cuda
@pytest.mark.engines_agree
def test_topology_moves_are_bit_identical_to_the_cuda_walk(three_gene_anchors):
    # A pass of topology moves differs bit for bit when a move does
    # (test_wgsl_walk.py::test_a_pass_of_topology_moves_matches_the_cuda_walk).
    s = three_gene_anchors
    trees = _walkers(s, 24, seed=1)
    _start, want, got = _both(s, trees, 20, _params(p_move_spr=0.6, p_move_nni=0.4))
    assert np.array_equal(got.move, want.move)
    assert np.array_equal(_canonical(got.state), want.state)
    assert np.array_equal(got.rng_states, want.rng_states)
    # The cases the surgery singles out, each reached, with how often.  The
    # selection offers only pairs the surgery accepts, so no step is refused.
    counts = {name: int(np.count_nonzero(got.flags & flag))
              for name, flag in (("root child", ROOT_CHILD), ("onto sibling", ONTO_SIBLING),
                                 ("refused", REFUSED))}
    assert counts["root child"] > 0 and counts["onto sibling"] > 0, counts
    assert counts["refused"] == 0, counts


@needs_cuda
def test_the_half_edge_floor_is_reached_alike(three_gene_anchors):
    # Edges near twice the floor make the graft's halves fall below it.
    s = three_gene_anchors
    trees = _walkers(s, 16, seed=2, lengths=(1e-7, 4e-6))
    _start, want, got = _both(s, trees, 12, _params(p_move_spr=1.0), seed=9)
    floors = int(np.count_nonzero(got.flags & HALF_FLOOR))
    assert floors > 0, floors
    assert np.array_equal(_canonical(got.state), want.state)


def _draws(start_state, moves, step):
    """The uniforms of a walker's step, replayed on the host."""
    from hifuku.wgsl.xoroshiro import next_word, uniform_float32
    state = [int(start_state[0]), int(start_state[1])]
    for kind in moves[:step]:
        for _ in range(WORDS[int(kind)]):
            next_word(state)
    return [uniform_float32(next_word(state)) for _ in range(WORDS[int(moves[step])])]


@needs_cuda
def test_the_first_slide_or_scale_lies_within_its_bound(three_gene_anchors):
    # Every step before it is bit-identical; at it, only the written lengths
    # may differ: a slide's edge by sigma times the normal's bound, a scale's
    # edges by the rounding of the factor.
    from hifuku.precision import normal_draw_error
    s = three_gene_anchors
    params = _params(p_move_spr=0.3, p_move_nni=0.3, p_move_slide=0.2, p_move_scale=0.2)
    trees = _walkers(s, 24, seed=3)
    start, want, got = _both(s, trees, 12, params, seed=4)
    n_nodes = want.state.shape[-1] // 4
    cw, gw = want.state, _canonical(got.state)
    sigma = float(np.float32(params.sigma_slide))
    # The moves read the topology and never the lengths, so every step's
    # topology, every move kind and the generator stream stay identical past
    # the first slide or scale.
    assert np.array_equal(got.move, want.move)
    assert np.array_equal(gw[:, :, :3 * n_nodes], cw[:, :, :3 * n_nodes])
    assert np.array_equal(got.rng_states, want.rng_states)
    for m in range(len(trees)):
        kinds = want.move[m]
        first = int(np.argmax(kinds >= 2)) if np.any(kinds >= 2) else len(kinds)
        assert np.array_equal(got.move[m, :first + 1], kinds[:first + 1])
        assert np.array_equal(gw[m, :first], cw[m, :first])
        if first == len(kinds):
            continue
        assert np.array_equal(gw[m, first, :3 * n_nodes], cw[m, first, :3 * n_nodes])
        lengths_w = gw[m, first, 3 * n_nodes:].astype(np.float64)
        lengths_c = cw[m, first, 3 * n_nodes:].astype(np.float64)
        if kinds[first] == 2:
            _u_move, _u_edge, u1, _u2 = _draws(start[m], kinds, first)
            # The bound reads the two draws only for their final rounding; any
            # draw lies below sqrt(-2 ln 1e-20) < 10, so 10 bounds that term,
            # and the factor covers the rounding of the product with sigma.
            z = 10.0
            step = sigma * normal_draw_error(np.float32(u1), z, z) * (1 + 2 ** -23)
            bound = step + np.spacing(np.abs(lengths_c).astype(np.float32)).astype(np.float64)
        else:
            bound = 2 * np.spacing(np.abs(lengths_c).astype(np.float32)).astype(np.float64)
        assert np.all(np.abs(lengths_w - lengths_c) <= bound), (m, first, int(kinds[first]))


@needs_cuda
def test_a_slide_past_zero_is_reflected_alike(three_gene_anchors):
    # Short edges and a wide step make most slides cross zero, where both
    # walks reflect the length.
    from hifuku.precision import normal_draw_error
    s = three_gene_anchors
    params = ArchiveParams(p_move_spr=0.0, p_move_nni=0.0, p_move_slide=1.0, p_move_scale=0.0,
                           sigma_slide=0.5)
    trees = _walkers(s, 32, seed=6, lengths=(0.001, 0.01))
    start, want, got = _both(s, trees, 1, params, seed=8)
    n_nodes = want.state.shape[-1] // 4
    lengths_c = want.state[:, 0, 3 * n_nodes:].astype(np.float64)
    lengths_w = _canonical(got.state)[:, 0, 3 * n_nodes:].astype(np.float64)
    assert np.all(np.nan_to_num(lengths_w) >= 0)
    sigma = float(np.float32(0.5))
    for m in range(len(trees)):
        _u_move, _u_edge, u1, _u2 = _draws(start[m], want.move[m], 0)
        # 10 bounds any draw (see the test above), and the factor the product.
        step = sigma * normal_draw_error(np.float32(u1), 10.0, 10.0) * (1 + 2 ** -23)
        bound = step + np.spacing(np.abs(lengths_c[m]).astype(np.float32)).astype(np.float64)
        assert np.all(np.abs(np.nan_to_num(lengths_w[m]) - np.nan_to_num(lengths_c[m])) <= bound)


def test_each_step_names_the_edges_it_changed(three_gene_anchors):
    # A fused walk rebuilds the transition matrices of the edges a step names,
    # as the CUDA walk reads schanged and sn_changed: a scale names every edge
    # (a count of -1), a slide its one edge, an interchange none, and a
    # prune-regraft the three it rewrote.  The root has no edge.
    from hifuku.walk_state import flatten_host
    from hifuku.wgsl.moves import walk_moves
    from hifuku.wgsl.xoroshiro import initial_states
    s = three_gene_anchors
    trees = _walkers(s, 24, seed=10)
    states = np.stack([canonical_flat(flatten_host(t.parent, t.left_child, t.right_child,
                                                   t.edge_len, t.n_nodes), t.n_nodes, t.n_leaves)
                       for t in trees])
    params = _params(p_move_spr=0.3, p_move_nni=0.3, p_move_slide=0.2, p_move_scale=0.2)
    got = walk_moves(states, initial_states(24, 12), 16, params)
    n_nodes = states.shape[1] // 4
    kinds_seen = set()
    for m in range(24):
        previous = states[m, 3 * n_nodes:4 * n_nodes - 1]
        for k in range(16):
            kind, named = int(got.move[m, k]), got.changed[m, k]
            lengths = got.state[m, k, 3 * n_nodes:4 * n_nodes - 1]
            moved = set(np.flatnonzero(lengths != previous).tolist())
            kinds_seen.add(kind)
            if kind == 3:
                assert got.n_changed[m, k] == -1
            else:
                assert got.n_changed[m, k] == 3
                assert moved <= set(int(v) for v in named if v >= 0), (m, k, kind)
            if kind == 2:
                assert named[0] >= 0 and named[1] == -1 and named[2] == -1
            if kind == 1:
                assert np.all(named == -1)
            if kind == 0:
                assert np.all(named >= 0)
            previous = lengths
    assert kinds_seen == {0, 1, 2, 3}


def test_a_malformed_state_is_refused(three_gene_anchors):
    # The kernel's search follows child links from the root at node
    # n_nodes - 1; a state whose links disagree could send it round a cycle.
    from hifuku.walk_state import flatten_host
    from hifuku.wgsl.moves import walk_moves
    from hifuku.wgsl.xoroshiro import initial_states
    s = three_gene_anchors
    tree = _walkers(s, 1, seed=12)[0]
    good = flatten_host(tree.parent, tree.left_child, tree.right_child, tree.edge_len,
                        tree.n_nodes)
    n_nodes = tree.n_nodes
    cycle = good.copy()
    v = tree.n_leaves                       # an internal node below the root
    child = int(round(cycle[n_nodes + v]))
    if child >= tree.n_leaves:
        cycle[n_nodes + child] = v          # its child names it as a child
    else:
        cycle[n_nodes + v] = n_nodes - 1    # it names the root as a child
    rootless = good.copy()
    rootless[n_nodes - 1] = 0.0             # the last node has a parent
    for bad in (cycle, rootless):
        with pytest.raises(ValueError, match="walker 0"):
            walk_moves(bad[None, :], initial_states(1, 1), 2, _params(p_move_nni=1.0))


@needs_cuda
def test_walk_gpu_refuses_generator_states_of_the_wrong_shape(three_gene_anchors):
    from hifuku.gpu_walk import walk_gpu
    from hifuku.substitution import jc69
    from hifuku.wgsl.xoroshiro import initial_states
    s = three_gene_anchors
    trees = _walkers(s, 3, seed=13)
    with pytest.raises(ValueError, match="rng_states"):
        walk_gpu(trees, initial_states(1, 1), 2, s["r1"], s["r2"], s["r3"], s["alns"]["A"],
                 jc69(), s["triangle"], s["tt"], _params(p_move_spr=1.0))


def _valid(state, n_leaves):
    n_nodes = len(state) // 4
    parent = np.rint(state[:n_nodes]).astype(int)
    left = np.rint(state[n_nodes:2 * n_nodes]).astype(int)
    right = np.rint(state[2 * n_nodes:3 * n_nodes]).astype(int)
    assert parent[n_nodes - 1] == -1
    for v in range(n_leaves, n_nodes):
        assert parent[left[v]] == v and parent[right[v]] == v
    seen, stack = set(), [n_nodes - 1]
    while stack:
        v = stack.pop()
        seen.add(v)
        if v >= n_leaves:
            stack += [left[v], right[v]]
    assert seen == set(range(n_nodes))


@pytest.mark.parametrize("n_taxa", [4, 5])
def test_small_trees_stay_valid_and_are_never_refused(n_taxa):
    # The selection offers only prunes that leave two leaves behind and only
    # graft edges the surgery accepts, so even the smallest trees always move;
    # a refused step would leave the tree as it was and name no edge.
    from hifuku.walk_state import flatten_host
    from hifuku.synthetic_trees import random_newick
    from hifuku.taxa import TaxonTable
    from hifuku.wgsl.moves import walk_moves
    from hifuku.wgsl.xoroshiro import initial_states
    table = TaxonTable()
    trees = [read_tree(random_newick(n_taxa, k), table, from_string=True) for k in range(32)]
    states = np.stack([canonical_flat(flatten_host(t.parent, t.left_child, t.right_child,
                                                   t.edge_len, t.n_nodes), t.n_nodes, n_taxa)
                       for t in trees])
    got = walk_moves(states, initial_states(32, 1), 16, _params(p_move_spr=1.0))
    assert not np.any(got.flags & REFUSED)
    assert np.any(got.flags & ROOT_CHILD)
    for m in range(32):
        previous = states[m]
        for k in range(16):
            _valid(got.state[m, k], n_taxa)
            if got.flags[m, k] & REFUSED:
                assert np.array_equal(got.state[m, k], previous)
                assert np.all(got.changed[m, k] == -1)
            previous = got.state[m, k]


def test_walkers_beyond_one_dispatch(three_gene_anchors, monkeypatch):
    import hifuku.wgsl.moves as moves
    from hifuku.walk_state import flatten_host
    from hifuku.wgsl.xoroshiro import initial_states
    s = three_gene_anchors
    trees = _walkers(s, 70, seed=5)
    states = np.stack([flatten_host(t.parent, t.left_child, t.right_child, t.edge_len, t.n_nodes)
                       for t in trees])
    params = _params(p_move_spr=0.4, p_move_nni=0.3, p_move_slide=0.2, p_move_scale=0.1)
    whole = moves.walk_moves(states, initial_states(70, 2), 5, params)
    monkeypatch.setattr(moves, "workgroup_limit", lambda: 1)
    parts = moves.walk_moves(states, initial_states(70, 2), 5, params)
    # The root's length is NaN in a state flattened from a tree.
    assert np.array_equal(parts.state, whole.state, equal_nan=True)
    assert np.array_equal(parts.rng_states, whole.rng_states)
