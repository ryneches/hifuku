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


@pytest.mark.parametrize("mix", [TOPOLOGY, EVERY], ids=["topology", "every"])
def test_the_incremental_pass_equals_the_full_pass(three_gene_anchors, monkeypatch, mix):
    s = three_gene_anchors
    trees = _walkers(s, 24, seed=11)
    _assert_same_pass(_pass(s, trees, 8, mix, False, monkeypatch),
                      _pass(s, trees, 8, mix, True, monkeypatch))
