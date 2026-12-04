"""A survey pass on a WebGPU device, against the CUDA walk kernel.

From the same parents and generator words, the WGSL pass and ``walk_gpu``
draw the same moves and the same generator stream.  Topology moves give the
same trees bit for bit; the fitness and the niche agree within the derived
bounds of the stage kernels.
"""
import numpy as np
import pytest

from hifuku.params import ArchiveParams
from hifuku.synthetic_trees import ordered_random_newick
from hifuku.tree_io import read_tree
from hifuku.walk_state import EMPTY_FITNESS, canonical_flat
from tests.wgsl_support import needs_device

pytestmark = needs_device

try:
    from numba import cuda
    _CUDA = cuda.is_available()
except Exception:  # noqa: BLE001 - any failure to load CUDA means no CUDA
    _CUDA = False

needs_cuda = pytest.mark.skipif(not _CUDA, reason="needs a CUDA device")

TOPOLOGY = dict(p_move_spr=0.5, p_move_nni=0.5, p_move_slide=0.0, p_move_scale=0.0)
EVERY = dict(p_move_spr=0.3, p_move_nni=0.3, p_move_slide=0.2, p_move_scale=0.2)


def _walkers(s, n, seed, lengths=(0.05, 0.5)):
    rng = np.random.default_rng(seed)
    labels = list(s["r1"].leaf_labels)
    return [read_tree(ordered_random_newick(labels, rng, lengths), s["tt"], from_string=True)
            for _ in range(n)]


def _walk_tree(s, trees):
    from hifuku.archive import _set_global_leaf_indices
    from hifuku.walk_state import canon_leaf_names, relabel_to
    for t in (s["r1"], s["r2"], s["r3"], *trees):
        _set_global_leaf_indices(t, s["tt"])
    canon = canon_leaf_names(trees[0], s["tt"])
    return relabel_to(trees[0], canon, s["tt"]), canon


def _parents(s, trees):
    """Each tree packed in the shared leaf order and in canonical form."""
    from hifuku.walk_state import flatten_host, relabel_to
    walk_tree, canon = _walk_tree(s, trees)
    rows = []
    for t in trees:
        c = relabel_to(t, canon, s["tt"])
        edge = np.where(np.isfinite(c.edge_len), c.edge_len, 0.0)
        rows.append(canonical_flat(flatten_host(c.parent, c.left_child, c.right_child,
                                                edge, c.n_nodes), c.n_nodes, c.n_leaves))
    return walk_tree, np.stack(rows)


def _walk(s, trees, K, mix, capacity=None, seed=7, extent=None):
    """A WGSL walk whose pool holds each tree as a parent, and its slots."""
    from hifuku.constants import ARCHIVE_CELL
    from hifuku.constants import ARCHIVE_GPU_EXTENT as default_extent
    ARCHIVE_GPU_EXTENT = extent or default_extent
    from hifuku.substitution import jc69
    from hifuku.walk_state import device_grid
    from hifuku.wgsl.archive import WgslArchive
    from hifuku.wgsl.walk import WgslWalk
    from hifuku.wgsl.xoroshiro import initial_states

    M = len(trees)
    walk_tree, parents = _parents(s, trees)
    _n_off, n_side, _lo, sink = device_grid(ARCHIVE_CELL, 0.0, ARCHIVE_GPU_EXTENT)
    arch = WgslArchive(n_niche=sink + 1, capacity=capacity or (M + M * K + 8),
                       state_dim=parents.shape[1], n_cand=max(M * K, M))
    # The parents go to niches of the first row, which no walker reaches.
    arch.place_candidates(np.arange(M, dtype=np.int32), np.full(M, -5000.0, np.float32),
                          parents, np.zeros(M), sink=sink)
    by_niche = dict(zip(arch.read("niche", 0, M).tolist(), range(M)))
    slots = np.array([by_niche[m] for m in range(M)], dtype=np.int32)
    walk = WgslWalk(arch, walk_tree, (s["r1"], s["r2"], s["r3"]), s["triangle"],
                    s["alns"]["A"], jc69(), ArchiveParams(**mix), M, K,
                    ARCHIVE_CELL, 0.0, ARCHIVE_GPU_EXTENT)
    start = initial_states(M, seed)
    walk.set_rng(start)
    return walk, slots, start, parents


def _cuda(s, parents_trees, start, K, mix):
    from hifuku.gpu_walk import walk_gpu
    from hifuku.substitution import jc69
    return walk_gpu(parents_trees, start, K, s["r1"], s["r2"], s["r3"], s["alns"]["A"],
                    jc69(), s["triangle"], s["tt"], ArchiveParams(**mix))


def _tree(s, walk_tree, row):
    from hifuku.walk_state import tree_from_state
    names = list(walk_tree.names[:walk_tree.n_leaves])
    return tree_from_state(row, names, walk_tree.n_nodes, walk_tree.n_leaves, s["tt"])


def _assert_fitness_and_niche(s, walk_tree, got, want, steps):
    """Fitness within the walker bound; a niche apart only at a cell edge."""
    from hifuku.constants import ARCHIVE_CELL, ARCHIVE_GPU_EXTENT
    from hifuku.precision import lambda_tolerance
    from hifuku.walk_state import device_grid
    from tests.test_wgsl_walker_likelihood import _bound, _cuda_kind

    n_off, n_side, _lo, _sink = device_grid(ARCHIVE_CELL, 0.0, ARCHIVE_GPU_EXTENT)
    aln, kind = s["alns"]["A"], _cuda_kind()
    from hifuku.substitution import jc69
    model = jc69()
    for m, k in steps:
        tree = _tree(s, walk_tree, want.state[m, k])
        bound = _bound(tree, aln, model, kind)
        assert abs(float(got["fitness"][m, k]) - float(want.fitness[m, k])) <= bound, (m, k)
        g, w = int(got["niche"][m, k]), int(want.niche[m, k])
        if g == w:
            continue
        lam, ff = lambda_tolerance(tree, s["triangle"], s["tt"], "float-float", "float64")
        _lam, f32 = lambda_tolerance(tree, s["triangle"], s["tt"], "float32", "float64")
        for axis, (gi, wi) in enumerate(((g // n_side, w // n_side), (g % n_side, w % n_side))):
            if gi != wi:
                edge = (max(gi, wi) - n_off) * ARCHIVE_CELL
                assert abs(lam[axis] - edge) <= max(ff, f32), (m, k, axis)


@needs_cuda
def test_a_pass_of_topology_moves_matches_the_cuda_walk(three_gene_anchors):
    s = three_gene_anchors
    trees = _walkers(s, 24, seed=3)
    K = 6
    walk, slots, start, _parents_rows = _walk(s, trees, K, TOPOLOGY)
    walk.run_pass(slots, np.arange(24, dtype=np.int32))
    got = walk.candidates()
    want = _cuda(s, trees, start, K, TOPOLOGY)
    np.testing.assert_array_equal(got["move"], want.move)
    np.testing.assert_array_equal(got["state"], want.state)
    np.testing.assert_array_equal(walk.rng(), want.rng_states)
    walk_tree, _ = _walk_tree(s, trees)
    _assert_fitness_and_niche(s, walk_tree, got, want,
                              [(m, k) for m in range(24) for k in range(K)])


@needs_cuda
def test_with_every_move_the_pass_matches_up_to_the_first_slide_or_scale(three_gene_anchors):
    s = three_gene_anchors
    trees = _walkers(s, 24, seed=5)
    K = 8
    walk, slots, start, _ = _walk(s, trees, K, EVERY)
    walk.run_pass(slots, np.arange(24, dtype=np.int32))
    got = walk.candidates()
    want = _cuda(s, trees, start, K, EVERY)
    # The move kinds and the generator words depend on no length.
    np.testing.assert_array_equal(got["move"], want.move)
    np.testing.assert_array_equal(walk.rng(), want.rng_states)
    steps = []
    for m in range(24):
        kinds = want.move[m]
        first = int(np.argmax(kinds >= 2)) if np.any(kinds >= 2) else K
        np.testing.assert_array_equal(got["state"][m, :first], want.state[m, :first])
        steps += [(m, k) for k in range(first)]
    assert steps
    walk_tree, _ = _walk_tree(s, trees)
    _assert_fitness_and_niche(s, walk_tree, got, want, steps)


@needs_cuda
def test_two_passes_continue_one_generator_stream(three_gene_anchors):
    from hifuku.walk_state import tree_from_state
    s = three_gene_anchors
    trees = _walkers(s, 16, seed=9)
    K = 3
    walk, slots, start, _ = _walk(s, trees, K, TOPOLOGY)
    walk.run_pass(slots, np.arange(16, dtype=np.int32))
    second = slots[::-1].copy()
    walk.run_pass(second, np.arange(16, dtype=np.int32)[::-1].copy())
    got = walk.candidates()
    first = _cuda(s, trees, start, K, TOPOLOGY)
    walk_tree, _ = _walk_tree(s, trees)
    again = [trees[m] for m in range(16)][::-1]
    want = _cuda(s, again, first.rng_states, K, TOPOLOGY)
    np.testing.assert_array_equal(got["move"], want.move)
    np.testing.assert_array_equal(got["state"], want.state)
    np.testing.assert_array_equal(walk.rng(), want.rng_states)


def test_the_candidates_are_in_canonical_form_and_placed_in_the_pool(three_gene_anchors):
    """70 walkers, past one workgroup and not a multiple of it."""
    s = three_gene_anchors
    trees = _walkers(s, 70, seed=11)
    K = 3
    walk, slots, _start, _ = _walk(s, trees, K, EVERY)
    walk.run_pass(slots, np.arange(70, dtype=np.int32))
    got = walk.candidates()
    n_nodes = got["state"].shape[-1] // 4
    for row in got["state"].reshape(-1, 4 * n_nodes):
        np.testing.assert_array_equal(canonical_flat(row, n_nodes, (n_nodes + 1) // 2), row)
    assert (got["flag"] == 0).all()
    assert np.isfinite(got["fitness"]).all()
    assert (got["parent_fitness"] == np.float32(-5000.0)).all()
    assert np.isfinite(got["z"]).all() and (got["z"] >= 0).all() and (got["z"] > 0).any()
    # The residual keeps both words of the placement's float-float value: the
    # placement's output still holds the last step's.
    from hifuku.wgsl.walk import _PLACE_Z
    from hifuku.wgsl.placement import _OUT_STRIDE
    place = walk.resident.read("walk_place_out", 0, 70 * _OUT_STRIDE).reshape(70, -1)
    words = place[:, _PLACE_Z:_PLACE_Z + 2].view(np.float32).astype(np.float64)
    np.testing.assert_array_equal(got["z"][:, K - 1], words[:, 0] + words[:, 1])
    assert (words[:, 1] != 0).any()
    # Each niche the pass reached holds its best candidate.
    best = {}
    for niche, fit in zip(got["niche"].ravel(), got["fitness"].ravel()):
        best[int(niche)] = max(best.get(int(niche), -np.inf), float(fit))
    arch = walk.archive
    n = arch.occupied_slots()
    pool = dict(zip(arch.read("niche", 0, n).tolist(), arch.read("fitness", 0, n).tolist()))
    for niche, fit in best.items():
        assert pool[niche] == fit
    outcome, _gain = arch.outcomes()
    assert (outcome > 0).sum() == len(best)


def test_the_floor_flags_a_candidate_below_it_and_empties_its_fitness(three_gene_anchors):
    s = three_gene_anchors
    trees = _walkers(s, 24, seed=13)
    K = 4
    walk, slots, start, _ = _walk(s, trees, K, EVERY)
    walk.run_pass(slots, np.arange(24, dtype=np.int32))
    free = walk.candidates()
    floor = float(np.median(free["fitness"]))
    walk.set_rng(start)
    walk.run_pass(slots, np.arange(24, dtype=np.int32), logl_floor=floor)
    gated = walk.candidates()
    np.testing.assert_array_equal(gated["state"], free["state"])
    below = free["fitness"] < np.float32(floor)
    assert below.any() and not below.all()
    np.testing.assert_array_equal(gated["flag"], np.where(below, 2, 0))
    np.testing.assert_array_equal(gated["fitness"],
                                  np.where(below, EMPTY_FITNESS, free["fitness"]))


def test_a_candidate_off_the_chart_is_flagged_and_claims_nothing(three_gene_anchors):
    """A grid of 10 by 10 cells of 0.02 around the origin holds few walkers."""
    s = three_gene_anchors
    trees = _walkers(s, 24, seed=19)
    walk, slots, _start, _ = _walk(s, trees, 2, EVERY, extent=0.1)
    before = walk.archive.occupied_slots()
    walk.run_pass(slots, np.arange(24, dtype=np.int32))
    got = walk.candidates()
    off = got["niche"] == walk.sink
    assert off.any()
    np.testing.assert_array_equal(got["flag"][off], 1)
    np.testing.assert_array_equal(got["fitness"][off], EMPTY_FITNESS)
    # The parents hold niches 0 to 23 already; a candidate there fills no slot.
    reached = len(set(got["niche"][~off].ravel().tolist()) - set(range(24)))
    assert walk.archive.occupied_slots() == before + reached


def test_a_grid_in_two_dimensions_gives_the_same_pass(three_gene_anchors, monkeypatch):
    from hifuku.wgsl.resident import Resident
    s = three_gene_anchors
    trees = _walkers(s, 12, seed=17)
    walk, slots, start, _ = _walk(s, trees, 2, EVERY)
    walk.run_pass(slots, np.arange(12, dtype=np.int32))
    want = walk.candidates()
    real = Resident.grid
    monkeypatch.setattr(Resident, "grid", lambda self, g, limit=3: real(self, g, limit))
    walk2, slots2, _start, _ = _walk(s, trees, 2, EVERY)
    walk2.set_rng(start)
    walk2.run_pass(slots2, np.arange(12, dtype=np.int32))
    got = walk2.candidates()
    for name in ("state", "fitness", "niche", "move", "flag"):
        np.testing.assert_array_equal(got[name], want[name], err_msg=name)


def test_a_parent_slot_outside_the_claimed_slots_is_refused(three_gene_anchors):
    """A slot past the claimed ones holds a tree of zeros, which the walk
    would read as a parent and place with an impossible fitness."""
    s = three_gene_anchors
    trees = _walkers(s, 4, seed=23)
    walk, slots, _start, _ = _walk(s, trees, 2, EVERY)
    niches = np.arange(4, dtype=np.int32)
    for bad in (walk.archive.occupied_slots(), -1):
        wrong = slots.copy()
        wrong[0] = bad
        with pytest.raises(ValueError, match="slot"):
            walk.run_pass(wrong, niches)


def test_a_pool_too_small_for_a_pass_is_refused(three_gene_anchors):
    from hifuku.constants import ARCHIVE_CELL, ARCHIVE_GPU_EXTENT
    from hifuku.substitution import jc69
    from hifuku.wgsl.archive import WgslArchive
    from hifuku.wgsl.walk import WgslWalk
    s = three_gene_anchors
    trees = _walkers(s, 4, seed=1)
    walk_tree, parents = _parents(s, trees)
    arch = WgslArchive(n_niche=16, capacity=8, state_dim=parents.shape[1], n_cand=7)
    with pytest.raises(ValueError, match="candidate buffer"):
        WgslWalk(arch, walk_tree, (s["r1"], s["r2"], s["r3"]), s["triangle"],
                 s["alns"]["A"], jc69(), ArchiveParams(**EVERY), 4, 2,
                 ARCHIVE_CELL, 0.0, ARCHIVE_GPU_EXTENT)
