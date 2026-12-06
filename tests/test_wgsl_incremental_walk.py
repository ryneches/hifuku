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
    assert np.all(rebuilt <= 4), rebuilt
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
    """A branch scale writes every edge length, so the step after it rebuilds
    and peels everything; a slide after it is incremental again."""
    s = three_gene_anchors
    trees = _walkers(s, 16, seed=13)
    mix = dict(p_move_spr=0.0, p_move_nni=0.0, p_move_slide=0.5, p_move_scale=0.5)
    _assert_same_pass(_pass(s, trees, 8, mix, False, monkeypatch),
                      _pass(s, trees, 8, mix, True, monkeypatch))
