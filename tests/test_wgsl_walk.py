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
                          parents, np.zeros((M, 3)), sink=sink)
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
    # The residual and the chart coordinates keep both words of the
    # placement's float-float values: the placement's output still holds the
    # last step's.
    from hifuku.wgsl.placement import _OUT_STRIDE, OUT_LAMBDA1, OUT_LAMBDA2, OUT_Z
    place = walk.resident.read("walk_place_out", 0, 70 * _OUT_STRIDE).reshape(70, -1)

    def value(at):
        words = place[:, at:at + 2].view(np.float32).astype(np.float64)
        return words[:, 0] + words[:, 1], words[:, 1]

    z, z_low = value(OUT_Z)
    np.testing.assert_array_equal(got["z"][:, K - 1], z)
    assert (z_low != 0).any()
    np.testing.assert_array_equal(got["lam"][:, K - 1, 0], value(OUT_LAMBDA1)[0])
    np.testing.assert_array_equal(got["lam"][:, K - 1, 1], value(OUT_LAMBDA2)[0])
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


@pytest.mark.parametrize("limit", [3, 5])
def test_a_grid_in_two_dimensions_gives_the_same_pass(three_gene_anchors, monkeypatch,
                                                       limit):
    # A limit of 3 divides the workgroup counts of the pass; a limit of 5 gives
    # grids with workgroups past the last, which must do nothing.
    from hifuku.wgsl.resident import Resident
    s = three_gene_anchors
    trees = _walkers(s, 12, seed=17)
    walk, slots, start, _ = _walk(s, trees, 2, EVERY)
    walk.run_pass(slots, np.arange(12, dtype=np.int32))
    want = walk.candidates()
    real = Resident.grid
    monkeypatch.setattr(Resident, "grid", lambda self, g, _limit=limit: real(self, g, _limit))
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


def _new_walk(s, arch, walk_tree, M, K):
    from hifuku.constants import ARCHIVE_CELL, ARCHIVE_GPU_EXTENT
    from hifuku.substitution import jc69
    from hifuku.wgsl.walk import WgslWalk
    return WgslWalk(arch, walk_tree, (s["r1"], s["r2"], s["r3"]), s["triangle"],
                    s["alns"]["A"], jc69(), ArchiveParams(**EVERY), M, K,
                    ARCHIVE_CELL, 0.0, ARCHIVE_GPU_EXTENT)


def test_a_second_walk_on_one_pool_is_refused(three_gene_anchors):
    """Both would own the same device buffers, and the second would replace
    the first's."""
    s = three_gene_anchors
    trees = _walkers(s, 4, seed=29)
    walk, _slots, _start, _ = _walk(s, trees, 2, EVERY)
    walk_tree, _ = _walk_tree(s, trees)
    with pytest.raises(ValueError, match="already"):
        _new_walk(s, walk.archive, walk_tree, 4, 2)


@pytest.mark.parametrize("M, K", [(0, 2), (4, 0)])
def test_a_walk_without_walkers_or_steps_is_refused(three_gene_anchors, M, K):
    from hifuku.wgsl.archive import WgslArchive
    s = three_gene_anchors
    trees = _walkers(s, 4, seed=31)
    walk_tree, parents = _parents(s, trees)
    arch = WgslArchive(n_niche=16, capacity=8, state_dim=parents.shape[1], n_cand=8)
    with pytest.raises(ValueError, match="at least one"):
        _new_walk(s, arch, walk_tree, M, K)


def test_walkers_up_to_the_dispatch_limit_and_no_more(three_gene_anchors, monkeypatch):
    import hifuku.wgsl.device as device
    from hifuku.wgsl.archive import WgslArchive
    s = three_gene_anchors
    trees = _walkers(s, 4, seed=37)
    walk_tree, parents = _parents(s, trees)
    monkeypatch.setattr(device, "workgroup_limit", lambda: 3)
    arch = WgslArchive(n_niche=16, capacity=8, state_dim=parents.shape[1], n_cand=8)
    _new_walk(s, arch, walk_tree, 3, 2)
    arch = WgslArchive(n_niche=16, capacity=8, state_dim=parents.shape[1], n_cand=8)
    with pytest.raises(ValueError, match="dispatch dimension"):
        _new_walk(s, arch, walk_tree, 4, 2)


def test_each_flag_and_the_fitness_a_candidate_is_written_with(three_gene_anchors):
    """The candidate write against crafted stage outputs: off the chart, a peel
    past its exponent limit, NaN, -inf below a floor, a fitness exactly at the
    floor, one below it, and a valid one."""
    from hifuku.wgsl.archive import parent_threshold
    from hifuku.wgsl.placement import _OUT_STRIDE
    from hifuku.wgsl.walk import _PEEL_FITNESS, _PEEL_FLAG, _PEEL_STRIDE, _PLACE_NICHE
    s = three_gene_anchors
    trees = _walkers(s, 7, seed=41)
    walk, _slots, _start, _ = _walk(s, trees, 1, EVERY)
    floor = -1000.0
    at = parent_threshold(floor, 0.0)
    cases = [  # (fitness, overflow, off chart, flag, written fitness)
        (-50.0, 0, True, 1, EMPTY_FITNESS),
        (-50.0, 1, False, 3, EMPTY_FITNESS),
        (np.nan, 0, False, 3, np.nan),
        (-np.inf, 0, False, 3, EMPTY_FITNESS),
        (float(at), 0, False, 0, float(at)),
        (float(np.nextafter(at, np.float32(-np.inf))), 0, False, 2, EMPTY_FITNESS),
        (-50.0, 0, False, 0, -50.0),
    ]
    peel = np.zeros((7, _PEEL_STRIDE), np.uint32)
    place = np.zeros((7, _OUT_STRIDE), np.uint32)
    for m, (fit, overflow, off, _flag, _kept) in enumerate(cases):
        peel[m, _PEEL_FITNESS] = np.array(fit, np.float32).view(np.uint32)
        peel[m, _PEEL_FLAG] = overflow
        place[m, _PLACE_NICHE] = walk.sink if off else 5
    walk.resident.write("walk_peel_out", peel.ravel())
    walk.resident.write("walk_place_out", place.ravel())
    floor_bits = int(np.array(at).view(np.uint32))
    walk.resident.run([walk._glue_step("write_scalars", 7, (7, 1, 0, 1, floor_bits))])
    walk.archive.placement_steps(walk.sink, 7)       # makes the batch 7 for reading
    got = walk.candidates()
    np.testing.assert_array_equal(got["flag"][:, 0], [c[3] for c in cases])
    np.testing.assert_array_equal(got["fitness"][:, 0],
                                  np.array([c[4] for c in cases], np.float32))


def test_every_candidate_has_the_fitness_of_its_tree(three_gene_anchors):
    """After slides and scales too: each candidate's fitness is the fitness
    kernel's reading of the candidate's own tree."""
    from hifuku.pruning import _leaf_rows
    from hifuku.substitution import jc69
    from hifuku.wgsl.walker import walker_fitness
    s = three_gene_anchors
    trees = _walkers(s, 16, seed=43)
    K = 6
    walk, slots, _start, _ = _walk(s, trees, K, EVERY)
    walk.run_pass(slots, np.arange(16, dtype=np.int32))
    got = walk.candidates()
    assert (got["move"] >= 2).any()
    walk_tree, _ = _walk_tree(s, trees)
    rows = _leaf_rows(walk_tree, s["alns"]["A"], jc69())
    states = got["state"].reshape(-1, got["state"].shape[-1])
    want = walker_fitness(states, rows, s["alns"]["A"], jc69()).fitness.reshape(16, K)
    np.testing.assert_array_equal(got["fitness"], want)


def test_a_protein_walk_has_the_fitness_of_its_trees(tmp_path):
    from hifuku.alignment import load_alignment
    from hifuku.anchor_triangle import AnchorTriangle
    from hifuku.archive import _set_global_leaf_indices
    from hifuku.pruning import _leaf_rows
    from hifuku.substitution import lg
    from hifuku.synthetic_trees import random_newick
    from hifuku.taxa import TaxonTable
    from hifuku.walk_state import canon_leaf_names, device_grid, flatten_host, relabel_to
    from hifuku.wgsl.archive import WgslArchive
    from hifuku.wgsl.walk import WgslWalk
    from hifuku.wgsl.walker import walker_fitness
    from hifuku.wgsl.xoroshiro import initial_states

    rng = np.random.default_rng(3)
    taxa, M, K = 12, 8, 3
    fasta = tmp_path / "protein.fasta"
    fasta.write_text("".join(f">t{i}\n{''.join(rng.choice(list('ACDEFGHIKLMNPQRSTVWY'), 40))}\n"
                             for i in range(taxa)))
    table = TaxonTable()
    trees = [read_tree(random_newick(taxa, 5 + k), table, from_string=True)
             for k in range(M + 3)]
    aln, model = load_alignment(str(fasta), table), lg()
    for t in trees:
        _set_global_leaf_indices(t, table)
    canon = canon_leaf_names(trees[0], table)
    walk_tree = relabel_to(trees[0], canon, table)
    rows = []
    for t in trees[:M]:
        c = relabel_to(t, canon, table)
        rows.append(canonical_flat(flatten_host(c.parent, c.left_child, c.right_child,
                                                np.nan_to_num(c.edge_len), c.n_nodes),
                                   c.n_nodes, c.n_leaves))
    parents = np.stack(rows)
    _n_off, _n_side, _lo, sink = device_grid(0.02, 0.0, 4.0)
    arch = WgslArchive(n_niche=sink + 1, capacity=M * (K + 1), state_dim=parents.shape[1],
                       n_cand=M * K)
    arch.place_candidates(np.arange(M, dtype=np.int32), np.full(M, -1.0e5, np.float32),
                          parents, np.zeros((M, 3)), sink=sink)
    by_niche = dict(zip(arch.read("niche", 0, M).tolist(), range(M)))
    slots = np.array([by_niche[m] for m in range(M)], np.int32)
    walk = WgslWalk(arch, walk_tree, trees[M:M + 3], AnchorTriangle.from_anchors(*trees[M:]),
                    aln, model, ArchiveParams(**EVERY), M, K, 0.02, 0.0, 4.0)
    walk.set_rng(initial_states(M, 4))
    walk.run_pass(slots, np.arange(M, dtype=np.int32))
    got = walk.candidates()
    states = got["state"].reshape(-1, parents.shape[1])
    want = walker_fitness(states, _leaf_rows(walk_tree, aln, model), aln, model)
    np.testing.assert_array_equal(got["fitness"].ravel(), want.fitness)


@needs_cuda
def test_a_pass_from_the_elites_of_the_last_pass(three_gene_anchors):
    """The second pass walks from the trees the first one placed."""
    from hifuku.walk_state import tree_from_state
    s = three_gene_anchors
    trees = _walkers(s, 16, seed=47)
    K = 3
    walk, slots, start, _ = _walk(s, trees, K, TOPOLOGY)
    walk.run_pass(slots, np.arange(16, dtype=np.int32))
    arch = walk.archive
    n = arch.occupied_slots()
    fresh = np.arange(16, n, dtype=np.int32)
    fresh = fresh[arch.read("fitness", 16, n) > np.float32(-1.0e29)][:16]
    assert fresh.size == 16
    # Read before the pass, which can improve the very slots it walks from.
    walk_tree, _ = _walk_tree(s, trees)
    names = list(walk_tree.names[:walk_tree.n_leaves])
    elites = [tree_from_state(arch.read_state(int(slot)), names, walk_tree.n_nodes,
                              walk_tree.n_leaves, s["tt"]) for slot in fresh]
    walk.run_pass(fresh, arch.read("niche", 0, n)[fresh])
    got = walk.candidates()
    first = _cuda(s, trees, start, K, TOPOLOGY)
    want = _cuda(s, elites, first.rng_states, K, TOPOLOGY)
    np.testing.assert_array_equal(got["move"], want.move)
    np.testing.assert_array_equal(got["state"], want.state)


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
