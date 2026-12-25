"""The incremental walk gives every candidate bit for bit as the full walk.

After the first step of a pass, the incremental walk rebuilds only the
transition matrices whose edge length changed, and peels only the nodes above
a change.  A full walk rebuilds and peels everything at every step.  Both run
on the same device from the same parents and generator words, so any
difference in a candidate is a defect of the incremental path.
"""
import numpy as np
import pytest

from tests.test_wgsl_walk import EVERY, TOPOLOGY, _walk, _walkers
from tests.wgsl_support import needs_device

pytestmark = needs_device


def _pass(s, trees, K, mix, incremental, monkeypatch):
    """The candidates of one pass of a walk, incremental or full."""
    import hifuku.wgsl.walk as walk_module
    original = walk_module.WgslWalk.__init__

    def init(self, *args, **kwargs):
        original(self, *args, incremental=incremental, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(walk_module.WgslWalk, "__init__", init)
        walk, slots, _start, _parents = _walk(s, trees, K, mix)
    walk.run_pass(slots, np.arange(len(trees), dtype=np.int32))
    out = walk.candidates()   # state, niche, fitness, z, move, flag, parent_fitness
    walk.archive.walk = None
    return out


def _two_passes(s, trees, K, mix, incremental, monkeypatch):
    """The candidates of the second of two passes, each from the same slots."""
    import hifuku.wgsl.walk as walk_module
    original = walk_module.WgslWalk.__init__

    def init(self, *args, **kwargs):
        original(self, *args, incremental=incremental, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(walk_module.WgslWalk, "__init__", init)
        walk, slots, _start, _parents = _walk(s, trees, K, mix)
    niches = np.arange(len(trees), dtype=np.int32)
    walk.run_pass(slots, niches)
    walk.run_pass(slots[::-1].copy(), niches[::-1].copy())
    out = walk.candidates()
    walk.archive.walk = None
    return out


def _protein_pass(tmp_path, incremental, taxa=24, M=8, K=6):
    """One pass of a 20-state walk under LG, on a random protein alignment."""
    from hifuku.alignment import load_alignment
    from hifuku.anchor_triangle import AnchorTriangle
    from hifuku.archive import _set_global_leaf_indices
    from hifuku.params import ArchiveParams
    from hifuku.substitution import lg
    from hifuku.synthetic_trees import random_newick
    from hifuku.taxa import TaxonTable
    from hifuku.tree_io import read_tree
    from hifuku.walk_state import (canon_leaf_names, canonical_flat, device_grid,
                                   flatten_host, relabel_to)
    from hifuku.wgsl.archive import WgslArchive
    from hifuku.wgsl.walk import WgslWalk
    from hifuku.wgsl.xoroshiro import initial_states

    rng = np.random.default_rng(3)
    fasta = tmp_path / "protein.fasta"
    fasta.write_text("".join(f">t{i}\n{''.join(rng.choice(list('ACDEFGHIKLMNPQRSTVWY'), 60))}\n"
                             for i in range(taxa)))
    table = TaxonTable()
    trees = [read_tree(random_newick(taxa, 5 + k), table, from_string=True)
             for k in range(M + 3)]
    aln = load_alignment(str(fasta), table)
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
                    aln, lg(), ArchiveParams(**EVERY), M, K, 0.02, 0.0, 4.0,
                    incremental=incremental)
    walk.set_rng(initial_states(M, 4))
    walk.run_pass(slots, np.arange(M, dtype=np.int32))
    return walk.candidates()


def _zero_leaf_edges(trees):
    """Every leaf edge of length zero.  The first step must then rebuild those
    matrices although the zeroed history holds the same length, and sister
    leaves that differ at a site give it the likelihood zero, so the peel
    takes the floor."""
    for t in trees:
        t.edge_len[:t.n_leaves] = 0.0
    return trees


def _bits(a):
    return np.ascontiguousarray(a).view(np.uint8)


def _assert_same_pass(full, inc):
    assert full.keys() == inc.keys()
    for field in full:
        assert np.array_equal(_bits(full[field]), _bits(inc[field])), field


def _flags(walk, name):
    """The flags of the last step of the last pass, one row per walker."""
    return walk.resident.read(name, 0, walk.M * walk.n_nodes).reshape(walk.M, -1)


def test_a_later_step_rebuilds_only_the_changed_matrices(three_gene_anchors):
    """A topology move writes a few edge lengths, so the last step of a pass
    rebuilds a few matrices per walker, not all of them."""
    s = three_gene_anchors
    walk, slots, _start, _parents = _walk(s, _walkers(s, 16, seed=3), 4, TOPOLOGY)
    walk.run_pass(slots, np.arange(16, dtype=np.int32))
    rebuilt = _flags(walk, "walk_rebuild").sum(axis=1)
    # A prune-regraft writes three lengths and an interchange none.
    assert np.all(rebuilt <= 3), rebuilt
    # A prune-regraft writes edge lengths, and some walker drew one.
    assert rebuilt.sum() > 0
    walk.archive.walk = None


def test_a_later_step_peels_fewer_nodes_than_all(three_gene_anchors):
    """After topology moves, the last step of a pass peels the nodes above the
    change, not every internal node of every walker."""
    s = three_gene_anchors
    walk, slots, _start, _parents = _walk(s, _walkers(s, 16, seed=9), 4, TOPOLOGY)
    walk.run_pass(slots, np.arange(16, dtype=np.int32))
    from hifuku.wgsl.walker import peel_state_words
    block = peel_state_words(walk.n_leaves, s["alns"]["A"].patterns.shape[1])
    state = walk.resident.read("walk_peel_state", 0, walk.M * block).reshape(walk.M, block)
    peeled = state[:, walk.n_leaves:walk.n_nodes] == 0
    assert 0 < peeled.sum() < peeled.size
    walk.archive.walk = None


@pytest.mark.parametrize("mix", [TOPOLOGY, EVERY], ids=["topology", "every"])
def test_the_incremental_pass_equals_the_full_pass(three_gene_anchors, monkeypatch, mix):
    s = three_gene_anchors
    trees = _walkers(s, 24, seed=11)
    _assert_same_pass(_pass(s, trees, 8, mix, False, monkeypatch),
                      _pass(s, trees, 8, mix, True, monkeypatch))


@pytest.mark.wgsl_full
def test_a_protein_pass_equals_the_full_pass(tmp_path):
    # test_wgsl_walk.py::test_a_protein_walk_has_the_fitness_of_its_trees
    # checks an incremental LG walk against a full peel of each tree; the
    # state count changes only the peel and the matrices.
    _assert_same_pass(_protein_pass(tmp_path, False), _protein_pass(tmp_path, True))


def test_the_rebuild_leaves_an_unflagged_matrix_as_it_is(three_gene_anchors):
    """The masked rebuild writes no matrix whose flag is zero."""
    from hifuku.wgsl.resident import Step
    s = three_gene_anchors
    walk, _slots, _start, _parents = _walk(s, _walkers(s, 4, seed=23), 2, TOPOLOGY)
    r, count = walk.resident, walk.M * walk.n_nodes
    S2 = r._get("walk_pmat").size // count
    sentinel = np.float32(-7.0)
    r.write("walk_pmat", np.full(count * S2, sentinel, np.float32))
    r.write("walk_edge_lengths", np.full(count, 0.1, np.float32))
    flags = np.zeros(count, np.uint32)
    flags[3] = 1
    r.write("walk_rebuild", flags)
    r.run([Step(walk._stage["matrices"], r.grid(count),
                ("walk_model", "walk_edge_lengths", "walk_pmat", "walk_rebuild"),
                name="matrices", arithmetic=walk.arithmetic)])
    pmat = r.read("walk_pmat", 0, count * S2).reshape(count, S2)
    assert np.all(pmat[3] >= 0.0)
    assert np.all(np.delete(pmat, 3, axis=0) == sentinel)
    walk.archive.walk = None


def test_the_peel_keeps_the_partials_of_a_kept_node(three_gene_anchors):
    """A kept node's stored partials reach the root as they are: changing them
    changes the fitness, and peeling the node again restores it."""
    from hifuku.wgsl.resident import Step
    from hifuku.wgsl.walker import peel_state_words
    s = three_gene_anchors
    walk, slots, _start, _parents = _walk(s, _walkers(s, 4, seed=29), 2, TOPOLOGY)
    walk.run_pass(slots, np.arange(4, dtype=np.int32))
    r, M, L, N = walk.resident, walk.M, walk.n_leaves, walk.n_nodes
    P = s["alns"]["A"].patterns.shape[1]
    S = r._get("walk_pmat").size // (M * N * 4)
    block = peel_state_words(L, P)
    from hifuku.wgsl.walker import peel_blocks
    peel = Step(walk._stage["peel"], r.grid(M * peel_blocks(P)),
                ("walk_peel_inputs", "walk_orders", "walk_pmat", "walk_sites",
                 "walk_partials", "walk_peel_state"), name="peel")
    product = Step(walk._stage["product"], M,
                   ("walk_peel_inputs", "walk_sites", "walk_peel_out"),
                   name="product", arithmetic=walk.arithmetic)

    def fitness(keep_all):
        state = r.read("walk_peel_state", 0, M * block).reshape(M, block)
        state[:, :N] = 1 if keep_all else 0
        r.write("walk_peel_state", state.ravel())
        r.run([peel, product])
        out = r.read("walk_peel_out", 0, M * 8).reshape(M, 8)
        return out[:, 4].view(np.float32).copy()

    exact = fitness(keep_all=False)
    # The root's children: the last row of walker 0's post-order.
    root_row = r.read("walk_orders", 0, 3 * (L - 1)).reshape(L - 1, 3)[-1]
    child = int(max(root_row[1], root_row[2]))
    assert child >= L, "the root of walker 0 has two leaf children"
    at = (child - L) * S * P
    partials = r.read("walk_partials", 0, max(L - 2, 1) * S * P)
    partials[at:at + S * P] *= np.float32(0.5)
    r.write("walk_partials", partials)
    assert fitness(keep_all=True)[0] != exact[0]
    assert fitness(keep_all=False)[0] == exact[0]
    walk.archive.walk = None


def test_a_second_pass_equals_the_full_walk(three_gene_anchors, monkeypatch):
    """A pass that starts from the history of the pass before."""
    s = three_gene_anchors
    trees = _walkers(s, 16, seed=17)
    _assert_same_pass(_two_passes(s, trees, 4, EVERY, False, monkeypatch),
                      _two_passes(s, trees, 4, EVERY, True, monkeypatch))


def test_zero_length_leaf_edges_give_the_full_pass(three_gene_anchors, monkeypatch):
    import math
    from hifuku.constants import _SITE_L_FLOOR
    from hifuku.pruning import pattern_log_likelihoods
    from hifuku.substitution import jc69
    s = three_gene_anchors
    trees = _zero_leaf_edges(_walkers(s, 16, seed=19))
    # The fixture reaches the floor: on the host, some parent has a site of
    # likelihood zero, which the host floors.
    lowest = min(float(np.min(pattern_log_likelihoods(t, s["alns"]["A"], jc69())))
                 for t in trees)
    assert lowest <= math.log(_SITE_L_FLOOR) + 1.0
    _assert_same_pass(_pass(s, trees, 6, TOPOLOGY, False, monkeypatch),
                      _pass(s, trees, 6, TOPOLOGY, True, monkeypatch))


def test_a_pass_of_prune_regrafts_equals_the_full_pass(three_gene_anchors, monkeypatch):
    s = three_gene_anchors
    trees = _walkers(s, 16, seed=5)
    mix = dict(p_move_spr=1.0, p_move_nni=0.0, p_move_slide=0.0, p_move_scale=0.0)
    _assert_same_pass(_pass(s, trees, 8, mix, False, monkeypatch),
                      _pass(s, trees, 8, mix, True, monkeypatch))


def test_a_pass_of_branch_scales_equals_the_full_pass(three_gene_anchors, monkeypatch):
    """A branch scale writes every edge length, so the step that draws it
    rebuilds and peels everything; a slide after it rebuilds one matrix."""
    s = three_gene_anchors
    trees = _walkers(s, 16, seed=13)
    mix = dict(p_move_spr=0.0, p_move_nni=0.0, p_move_slide=0.5, p_move_scale=0.5)
    _assert_same_pass(_pass(s, trees, 8, mix, False, monkeypatch),
                      _pass(s, trees, 8, mix, True, monkeypatch))
