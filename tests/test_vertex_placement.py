"""A tree that is one of the chart's anchors is placed at that anchor's vertex.

Its squared distance to the anchor is zero on every engine (the self-distance
snap), and every engine then places it at the vertex exactly, with z zero,
in the niche the host's binning gives the vertex.  The solve would land
within rounding of the vertex, which lies on cell edges of the niche grid,
on a side that depends on the engine's arithmetic.
"""
import math

import numpy as np
import pytest

from hifuku.walk_state import VERTICES

try:
    from numba import cuda
    _CUDA = cuda.is_available()
except Exception:  # noqa: BLE001 - any failure to load CUDA means no CUDA
    _CUDA = False

#: A cell that divides 1, so every vertex coordinate lies on a cell edge.
CELL = 0.02


def _anchors(three_gene_anchors):
    from hifuku.archive import _set_global_leaf_indices
    s = three_gene_anchors
    anchors = [s["r1"], s["r2"], s["r3"]]
    for t in anchors:
        _set_global_leaf_indices(t, s["tt"])
    return s, anchors


def _host_niche(k):
    lam1, lam2 = VERTICES[k]
    return (math.floor(lam1 / CELL), math.floor(lam2 / CELL))


def test_the_host_places_each_anchor_at_its_vertex(three_gene_anchors):
    from hifuku.anchor_triangle import barycentric_from_squared
    from hifuku.archive import EliteArchive, locate_tree
    s, anchors = _anchors(three_gene_anchors)
    archive = EliteArchive(cell=CELL, origin=0.0)
    for k, tree in enumerate(anchors):
        lam1, lam2, z = locate_tree(tree, s["tt"], s["triangle"])
        assert (lam1, lam2, z) == (*VERTICES[k], 0.0), k
        assert archive.niche_of(lam1, lam2) == _host_niche(k)
    lam, z = barycentric_from_squared(0.3, 0.0, 0.5, s["triangle"])
    assert list(lam) == [0.0, 1.0, 0.0] and z == 0.0


@pytest.mark.skipif(not _CUDA, reason="needs a CUDA device")
def test_the_cuda_engine_places_each_anchor_at_its_vertex(three_gene_anchors):
    from hifuku.anchor_triangle import grid_extent
    from hifuku.gpu_walk import evaluate_gpu
    from hifuku.substitution import jc69
    from hifuku.walk_state import canon_leaf_names, relabel_to
    s, anchors = _anchors(three_gene_anchors)
    canon = canon_leaf_names(anchors[0], s["tt"])
    trees = [relabel_to(t, canon, s["tt"]) for t in anchors]
    _logl, ij = evaluate_gpu(trees, *anchors, s["alns"]["A"], jc69(), s["triangle"], s["tt"],
                             cell=CELL, origin=0.0, extent=grid_extent(s["triangle"], 0.0))
    assert [tuple(int(v) for v in row) for row in ij] == [_host_niche(k) for k in range(3)]


def test_the_wgsl_engine_places_each_anchor_at_its_vertex(three_gene_anchors):
    from tests.wgsl_support import _REASON
    if _REASON is not None:
        pytest.skip(_REASON)
    from hifuku.anchor_triangle import grid_extent
    from hifuku.device_backend import seed_state
    from hifuku.walk_state import canon_leaf_names, relabel_to
    from hifuku.wgsl import placement
    s, anchors = _anchors(three_gene_anchors)
    canon = canon_leaf_names(anchors[0], s["tt"])
    walk = relabel_to(anchors[0], canon, s["tt"])
    trees = [relabel_to(t, canon, s["tt"]) for t in anchors]
    chart = placement.chart_data(walk, anchors, s["triangle"], CELL, 0.0,
                                 grid_extent(s["triangle"], 0.0))
    states = np.asarray([seed_state(t, walk.n_nodes, walk.n_leaves) for t in trees], np.float32)
    p = placement.walker_placement(states, chart)
    for k in range(3):
        assert (p.lambda1[k], p.lambda2[k], p.z[k]) == (*VERTICES[k], 0.0), k
        assert tuple(int(v) for v in p.niche[k]) == _host_niche(k), k
