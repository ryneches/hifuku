"""Tests for the quartet phase of the CUDA walk.

Under the quartet metric, the CUDA walk kernel places each step's tree with
the quartet columns of the tree on the placement sample of the gene.  The
numba host path (:class:`hifuku.cpu_backend.QuartetPlacement`) is the oracle.
The device computes in float32, so a device reading and the host reading
agree within the sum of their two rounding bounds
(:mod:`hifuku.precision`).  The depth of the float32 reduction comes from
the sample size N_g and the block width.  The topology of each quartet must
be equal.

The synthetic-2d genes have eight taxa.  The tests on those genes set the
placement floor to four and build the chart without the pair gate, as
``tests/test_quartet_survey.py`` does.

CUDA required; skipped otherwise.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np
import pytest

try:
    from numba import cuda
    _CUDA = cuda.is_available()
except Exception:
    _CUDA = False

import hifuku.anchor_triangle as anchor_triangle_module
from hifuku.alignment import load_alignment
from hifuku.archive import _set_global_leaf_indices
from hifuku.chain_tree import nni_device_2d, spr_device_2d
from hifuku.constants import (_N_THREADS, ARCHIVE_CELL, QUARTET_N,
                              UNIT_ROUNDOFF)
from hifuku.cpu_backend import QuartetPlacement
from hifuku.metric import QuartetMetric
from hifuku.metric.quartet import _leaf_nodes, quartet_columns
from hifuku.metric.quartet_device import (quartet_column_device,
                                          quartet_column_pass_device)
from hifuku.nj import nj_tree
from hifuku.params import ArchiveParams
from hifuku.precision import (quartet_distance_error,
                              quartet_lambda_error,
                              quartet_squared_distance_error)
from hifuku.precision.bounds import _gamma
from hifuku.substitution import jc69, lg
from hifuku.taxa import TaxonTable

from tests.fixture_inputs import NCLDV_MARKERS, SYNTHETIC_2D
from tests.test_quartet_metric import scaled
from tests.test_quartet_survey import ungated_chart

pytestmark = pytest.mark.skipif(not _CUDA, reason="CUDA required")

needs_synthetic = pytest.mark.skipif(not (SYNTHETIC_2D / "geneA.fasta").exists(),
                                     reason="synthetic dataset absent")
needs_markers = pytest.mark.skipif(not (NCLDV_MARKERS / "capsid.faa").exists(),
                                   reason="NCLDV marker fixtures absent")

#: The marker genes of the chart.  The gene of the survey is the last one,
#: so its neighbor-joining tree is also anchor 3.
MARKER_GENES = ("dnapol", "rnapol1", "primase")


def elite_digest(archive) -> str:
    """The first 16 hex digits of a SHA-256 over every elite, in key order."""
    h = hashlib.sha256()
    for key in sorted(archive.keys):
        elite = archive.elites[key]
        h.update(repr((key, elite.logL, elite.z, elite.lam)).encode())
        h.update(archive.tree_at(key).as_newick().encode())
    return h.hexdigest()[:16]


# -- the bounds -------------------------------------------------------------------

def path_edges(*trees) -> int:
    """An upper bound on the edges that one central or pendant length sums."""
    return max(t.n_nodes for t in trees) - 1


def placement_edges(placement, tree) -> int:
    """``path_edges`` over a tree and the three anchors of a placement."""
    tri = placement.triangle
    return path_edges(tree, tri.r1, tri.r2, tri.r3)


def distance_bound(placement, tree, d) -> float:
    """The sum of the float32 device bound and the float64 host bound on d.

    ``d`` is the host reading.  The float32 bound takes the host reading plus
    its own bound, which is an upper bound on the exact d.
    """
    n, rho = placement.n, placement.triangle.tree_metric.rho
    e = placement_edges(placement, tree)
    host = quartet_distance_error(n, "float64", d, e, rho)
    return (quartet_distance_error(n, "float32", d + host, e, rho, threads=_N_THREADS)
            + host)


def lambda_bound(placement, tree, squared) -> float:
    """The sum of the float32 device bound and the float64 host bound on a
    coordinate."""
    n, rho = placement.n, placement.triangle.tree_metric.rho
    e = placement_edges(placement, tree)
    tri = placement.triangle
    return (quartet_lambda_error(squared, tri, n, "float32", e, rho, threads=_N_THREADS)
            + quartet_lambda_error(squared, tri, n, "float64", e, rho))


def assert_matches_host(placement, trees, squared, place):
    """Each device reading is within the bounds of the host reading."""
    metric = placement.triangle.tree_metric
    for tree, sq, (_z, lam1, lam2) in zip(trees, squared, place):
        want = metric.anchor_distances(tree, placement.table)
        for a in range(3):
            got = math.sqrt(sq[a])
            assert abs(got - want[a]) <= distance_bound(placement, tree, want[a])
        h1, h2, _hz = placement.locate(tree)
        bound = lambda_bound(placement, tree, want * want)
        assert abs(lam1 - h1) <= bound
        assert abs(lam2 - h2) <= bound


# -- the fixtures -----------------------------------------------------------------

@pytest.fixture(scope="module")
def markers():
    """The three marker genes, their NJ trees and a quartet chart on them."""
    tt = TaxonTable()
    alns = [load_alignment(str(NCLDV_MARKERS / f"{g}.faa"), tt) for g in MARKER_GENES]
    trees = [nj_tree(a, tt) for a in alns]
    chart = ungated_chart(QuartetMetric.from_anchors(trees), *trees)
    placement = QuartetPlacement.for_gene(chart, trees[2], tt, ARCHIVE_CELL,
                                          warn=False)
    return {"tt": tt, "alns": alns, "trees": trees, "chart": chart,
            "placement": placement, "model": lg()}


def walk_candidates(s, n_walkers=16, K=6, seed=3, placement=None, chart=None):
    """A walk on the device from the gene tree, and each candidate as a tree."""
    from hifuku.gpu_walk import walk_gpu
    from hifuku.walk_state import canon_leaf_names, tree_from_state
    from hifuku.wgsl.xoroshiro import initial_states
    trees = s["trees"]
    gene = trees[2]
    params = ArchiveParams(p_move_spr=0.3, p_move_nni=0.3, p_move_slide=0.3,
                           p_move_scale=0.1)
    result = walk_gpu([gene] * n_walkers, initial_states(n_walkers, seed), K,
                      *trees, s["alns"][2], s["model"], chart or s["chart"], s["tt"],
                      params, placement=placement or s["placement"])
    n_nodes = result.parents.shape[1] // 4
    names = canon_leaf_names(gene, s["tt"])
    candidates = [tree_from_state(row, names, n_nodes, (n_nodes + 1) // 2, s["tt"])
                  for row in result.state.reshape(-1, 4 * n_nodes)]
    return result, candidates


# -- the branch-score walk ------------------------------------------------------

#: The digest of the elites of the CUDA survey of
#: test_cuda_branch_score_survey_does_not_change, recorded from the code
#: before the CUDA walk could place trees with the quartet metric.
CUDA_BRANCH_SCORE_SURVEY_DIGEST = "6f7b876ab2ebd152"


@needs_synthetic
@pytest.mark.platform_pins
def test_cuda_branch_score_survey_does_not_change(three_gene_anchors):
    """A short CUDA branch-score survey of the synthetic gene A under JC69
    gives the digest of its elites that the code gave before the CUDA walk
    could place trees with the quartet metric."""
    from hifuku.gpu_walk import run_archive_gpu
    s = three_gene_anchors
    result = run_archive_gpu(s["r1"], s["r2"], s["r3"], s["alns"]["A"], jc69(),
                             [s["r1"]], s["triangle"], s["tt"], n_iters=4096,
                             seed=7, halt=False, n_walkers=64, walk_steps=4,
                             checkpoint_every=1024)
    assert result.archive.n_filled > 10
    assert elite_digest(result.archive) == CUDA_BRANCH_SCORE_SURVEY_DIGEST


#: The digest of the elites of the CUDA survey of
#: test_cuda_protein_branch_score_survey_does_not_change.  The same digest
#: comes from the code at commit 96db0b6, before the CUDA walk could place
#: trees with the quartet metric.
CUDA_PROTEIN_BRANCH_SCORE_SURVEY_DIGEST = "f6f0dec88bf63a44"


@needs_markers
@pytest.mark.platform_pins
def test_cuda_protein_branch_score_survey_does_not_change():
    """A short CUDA branch-score survey of the primase marker under LG gives
    the digest of its elites that the code gave before the CUDA walk could
    place trees with the quartet metric."""
    from hifuku.anchor_triangle import AnchorTriangle
    from hifuku.gpu_walk import run_archive_gpu
    tt = TaxonTable()
    alns = [load_alignment(str(NCLDV_MARKERS / f"{g}.faa"), tt) for g in MARKER_GENES]
    trees = [nj_tree(a, tt) for a in alns]
    triangle = AnchorTriangle.from_anchors(*trees)
    result = run_archive_gpu(*trees, alns[2], lg(), [trees[2]], triangle, tt,
                             n_iters=2048, seed=7, halt=False, n_walkers=64,
                             walk_steps=4, checkpoint_every=1024)
    assert result.archive.n_filled > 10
    assert elite_digest(result.archive) == CUDA_PROTEIN_BRANCH_SCORE_SURVEY_DIGEST


# -- the columns ------------------------------------------------------------------

@cuda.jit
def _columns_kernel(leaves, parent, pos, edge_len, top, cen, pen):
    m = cuda.blockIdx.x
    for q in range(cuda.threadIdx.x, leaves.shape[1], cuda.blockDim.x):
        t, c, p = quartet_column_device(m, q, leaves, parent, pos, edge_len)
        top[m, q] = t
        cen[m, q] = c
        pen[m, q] = p


def device_columns(trees, quartets, arrays=None):
    """The device columns of each tree, read with ``node_order_pos``.

    ``arrays`` is (parent, node_order_pos, edge_len) on the device.  When it
    is None, the arrays come from the trees, with the positions of
    :func:`hifuku.chain_tree._build_node_order`.
    """
    from hifuku.chain_tree import _build_node_order
    leaves = np.ascontiguousarray(_leaf_nodes(trees[0], quartets).T, dtype=np.int32)
    if arrays is None:
        parent = np.stack([t.parent for t in trees]).astype(np.int32)
        pos = np.stack([_build_node_order(t)[1] for t in trees]).astype(np.int32)
        edge = np.stack([t.edge_len for t in trees]).astype(np.float32)
        arrays = (cuda.to_device(parent), cuda.to_device(pos), cuda.to_device(edge))
    M, n = len(trees), quartets.shape[0]
    top = cuda.device_array((M, n), dtype=np.int32)
    cen = cuda.device_array((M, n), dtype=np.float32)
    pen = cuda.device_array((M, n), dtype=np.float32)
    _columns_kernel[M, _N_THREADS](cuda.to_device(leaves), *arrays, top, cen, pen)
    return top.copy_to_host(), cen.copy_to_host(), pen.copy_to_host()


def assert_columns_match(tree, quartets, top, cen, pen):
    """The topology is equal, and each length is within the bound of a sum
    of the same edges in float32 and in float64."""
    want_top, want_c, want_p = quartet_columns(tree, quartets)
    assert np.array_equal(top, want_top)
    k = path_edges(tree)
    rel = _gamma(k, UNIT_ROUNDOFF["float32"]) + _gamma(k, UNIT_ROUNDOFF["float64"])
    assert np.all(np.abs(cen - want_c) <= rel * want_c)
    assert np.all(np.abs(pen - want_p) <= rel * want_p)


@needs_markers
def test_device_columns_equal_the_host_columns(markers):
    _result, candidates = walk_candidates(markers, n_walkers=8, K=4)
    quartets = markers["placement"].table.quartets
    top, cen, pen = device_columns(candidates, quartets)
    for m, tree in enumerate(candidates):
        assert_columns_match(tree, quartets, top[m], cen[m], pen[m])


# -- the moves and node_order_pos -------------------------------------------------

@cuda.jit
def _moves_kernel(kind, a, b, parent, left, right, edge_len, node_order, pos,
                  leaf_cnt, n_leaves, n_nodes, dfs_nd, dfs_ph, applied):
    m = cuda.blockIdx.x
    if cuda.threadIdx.x == 0:
        changed = cuda.local.array(3, np.int32)
        if kind[m] == 0:
            nni_device_2d(m, a[m], b[m] == 1, parent, left, right, edge_len,
                          node_order, pos, leaf_cnt, n_leaves, dfs_nd, dfs_ph)
            applied[m] = 1
        else:
            spr_device_2d(m, a[m], b[m], parent, left, right, edge_len,
                          node_order, pos, leaf_cnt, n_leaves, n_nodes,
                          dfs_nd, dfs_ph, changed)
            applied[m] = 1 if changed[0] >= 0 else 0


def assert_post_order(node_order, pos, n_leaves):
    """``node_order_pos`` names the row of each internal node, and each
    internal child has a smaller row than its parent."""
    for row, (v, lc, rc) in enumerate(node_order):
        assert pos[v] == row
        for child in (lc, rc):
            if child >= n_leaves:
                assert pos[child] < row


@needs_markers
def test_node_order_pos_is_current_after_each_move(markers):
    """After an interchange, an applied prune-regraft and a refused one, the
    positions are a post-order of the moved tree, and the device columns
    read with them equal the host columns of the moved tree."""
    from hifuku.chain_tree import init_chain_trees_2d
    from hifuku.walk_state import (canon_leaf_names, flatten_host, relabel_to,
                                   tree_from_state)
    s = markers
    tt, gene = s["tt"], s["trees"][2]
    names = canon_leaf_names(gene, tt)
    start = relabel_to(gene, names, tt)
    n_leaves, n_nodes = start.n_leaves, start.n_nodes
    rng = np.random.default_rng(8)
    kinds, firsts, seconds = [], [], []
    for _ in range(12):                    # interchanges on both sides
        kinds.append(0)
        firsts.append(int(rng.integers(n_leaves, n_nodes - 1)))
        seconds.append(int(rng.integers(0, 2)))
    for _ in range(12):                    # prune-regrafts, some refused
        kinds.append(1)
        firsts.append(int(rng.integers(0, n_nodes - 1)))
        seconds.append(int(rng.integers(0, n_nodes - 1)))
    kinds.append(1)                        # a graft onto itself is refused
    firsts.append(5)
    seconds.append(5)
    M = len(kinds)
    ct = init_chain_trees_2d([start] * M, anchor_ref1=s["trees"][0],
                             anchor_ref2=s["trees"][1], anchor_ref3=s["trees"][2],
                             global_seed=0, alignment=s["alns"][2], model=s["model"])
    applied = cuda.device_array(M, dtype=np.int32)
    _moves_kernel[M, 32](
        cuda.to_device(np.array(kinds, dtype=np.int32)),
        cuda.to_device(np.array(firsts, dtype=np.int32)),
        cuda.to_device(np.array(seconds, dtype=np.int32)),
        ct.parent, ct.left_child, ct.right_child, ct.edge_len, ct.node_order,
        ct.node_order_pos, ct.subtree_leaf_cnt, np.int32(n_leaves),
        np.int32(n_nodes), ct.dfs_nd, ct.dfs_ph, applied)
    done = applied.copy_to_host()
    assert done[:12].all() and 0 < done[12:-1].sum() < 12 and done[-1] == 0
    order, pos = ct.node_order.copy_to_host(), ct.node_order_pos.copy_to_host()
    hp, hl, hr = (ct.parent.copy_to_host(), ct.left_child.copy_to_host(),
                  ct.right_child.copy_to_host())
    he = ct.edge_len.copy_to_host()
    quartets = s["placement"].table.quartets
    top, cen, pen = device_columns(
        [start] * M, quartets, (ct.parent, ct.node_order_pos, ct.edge_len))
    for m in range(M):
        assert_post_order(order[m], pos[m], n_leaves)
        moved = tree_from_state(flatten_host(hp[m], hl[m], hr[m], he[m], n_nodes),
                                names, n_nodes, n_leaves, tt)
        assert_columns_match(moved, quartets, top[m], cen[m], pen[m])


# -- the distances and the positions ----------------------------------------------

@needs_markers
@pytest.mark.parametrize("rho", [0.0, 0.3])
def test_device_distances_and_positions_are_within_the_bound(markers, rho):
    from hifuku.gpu_walk import evaluate_gpu
    s = markers
    chart, placement = s["chart"], s["placement"]
    if rho:
        metric = QuartetMetric(k=chart.tree_metric.k, rho=rho)
        chart = ungated_chart(metric, *s["trees"])
        placement = QuartetPlacement.for_gene(chart, s["trees"][2], s["tt"],
                                              ARCHIVE_CELL, n=placement.n)
    _result, candidates = walk_candidates(s, n_walkers=16, K=4, chart=chart,
                                          placement=placement)
    got = evaluate_gpu(candidates, *s["trees"], s["alns"][2], s["model"], chart,
                       s["tt"], placement=placement, detail=True)
    assert_matches_host(placement, candidates, got.squared, got.place)


@needs_markers
def test_each_walk_step_is_placed_within_the_bound(markers):
    """The walk kernel places the tree of each step after its move, so a
    stale traversal order after a move would show here.

    The walk kernel does not return its squared distances, so this test
    checks only the coordinates.  The host distances go in as the squared
    distances, and they set the bound on the coordinates.
    """
    result, candidates = walk_candidates(markers, n_walkers=24, K=8, seed=5)
    assert set(np.unique(result.move)) == {0, 1, 2, 3}
    placement = markers["placement"]
    metric = placement.triangle.tree_metric
    squared = [metric.anchor_distances(t, placement.table) ** 2 for t in candidates]
    assert_matches_host(placement, candidates, squared,
                        result.place.reshape(-1, 3))


@needs_markers
def test_the_eval_kernel_and_the_walk_kernel_read_a_tree_alike(markers):
    """Both kernels run the same quartet phase, so a candidate read again by
    the eval kernel gets the same position, bit for bit."""
    from hifuku.gpu_walk import evaluate_gpu
    s = markers
    result, candidates = walk_candidates(s, n_walkers=8, K=4)
    got = evaluate_gpu(candidates, *s["trees"], s["alns"][2], s["model"], s["chart"],
                       s["tt"], placement=s["placement"], detail=True)
    assert np.array_equal(got.place, result.place.reshape(-1, 3))


@needs_markers
def test_two_runs_give_the_same_bits(markers):
    from hifuku.gpu_walk import evaluate_gpu
    s = markers
    first, candidates = walk_candidates(s, n_walkers=8, K=4, seed=9)
    second, _ = walk_candidates(s, n_walkers=8, K=4, seed=9)
    assert np.array_equal(first.place, second.place)
    assert np.array_equal(first.state, second.state)
    runs = [evaluate_gpu(candidates, *s["trees"], s["alns"][2], s["model"],
                         s["chart"], s["tt"], placement=s["placement"], detail=True)
            for _ in range(2)]
    assert np.array_equal(runs[0].squared, runs[1].squared)


# -- a global rescaling -----------------------------------------------------------

@cuda.jit
def _scaled_lengths_kernel(leaves, parent, pos, edge_len, k, q_top, q_cen, x_out,
                           s_out):
    m = cuda.blockIdx.x
    ti = cuda.threadIdx.x
    sh = cuda.shared.array((3, _N_THREADS), np.float32)
    s = quartet_column_pass_device(ti, m, leaves.shape[1], leaves, parent, pos,
                                   edge_len, q_top, q_cen, sh)
    for q in range(ti, leaves.shape[1], _N_THREADS):
        x_out[m, q] = k * (q_cen[m, q] / s) if s != 0 else np.float32(0.0)
    if ti == 0:
        s_out[m] = s


@needs_markers
def test_a_tree_and_its_rescaled_copy_are_at_distance_zero(markers):
    """The device reads a tree T, and 2T, 0.25T and 2.5T, against the anchor
    table that the device reads from T itself.  A power-of-two factor
    multiplies every float32 length exactly, so the distance is exactly 0.
    A factor of 2.5 rounds, and the distance is within the float32 bound of
    0 for two device readings."""
    from hifuku.chain_tree import _build_node_order
    from hifuku.cpu_backend import QuartetPlacement as Placement
    from hifuku.gpu_walk import evaluate_gpu
    from hifuku.metric.quartet import AnchorTable
    s = markers
    gene, placement = s["trees"][2], s["placement"]
    quartets = placement.table.quartets
    n = quartets.shape[0]
    leaves = np.ascontiguousarray(_leaf_nodes(gene, quartets).T, dtype=np.int32)
    k = np.float32(placement.triangle.tree_metric.k)
    top = cuda.device_array((1, n), dtype=np.int8)
    cen = cuda.device_array((1, n), dtype=np.float32)
    x = cuda.device_array((1, n), dtype=np.float32)
    s_out = cuda.device_array(1, dtype=np.float32)
    _scaled_lengths_kernel[1, _N_THREADS](
        cuda.to_device(leaves), cuda.to_device(gene.parent[None].astype(np.int32)),
        cuda.to_device(_build_node_order(gene)[1][None].astype(np.int32)),
        cuda.to_device(gene.edge_len[None].astype(np.float32)), k, top, cen, x,
        s_out)
    own = AnchorTable(quartets=quartets,
                      topology=np.repeat(top.copy_to_host(), 3, axis=0),
                      x=np.repeat(x.copy_to_host(), 3, axis=0).astype(np.float64),
                      s=np.repeat(s_out.copy_to_host(), 3).astype(np.float64))
    device_table = Placement(triangle=placement.triangle, table=own, n=n)
    trees = [scaled(gene, f) for f in (1.0, 2.0, 0.25, 2.5)]
    got = evaluate_gpu(trees, *s["trees"], s["alns"][2], s["model"], s["chart"],
                       s["tt"], placement=device_table, detail=True)
    assert np.all(got.squared[:3] == 0.0)
    # The float32 bound covers a second tree read on the device.
    e = placement_edges(placement, gene)
    bound = quartet_squared_distance_error(n, "float32", 0.0, e, threads=_N_THREADS)
    assert np.all(got.squared[3] <= bound)
    # Against the host table, the readings of T, 2T and 0.25T are the same
    # bits.  The exact distance to anchor 3, which is T, is 0, so the device
    # reading is within the float32 bound of 0.
    host = evaluate_gpu(trees, *s["trees"], s["alns"][2], s["model"], s["chart"],
                        s["tt"], placement=placement, detail=True)
    assert np.array_equal(host.squared[0], host.squared[1])
    assert np.array_equal(host.squared[0], host.squared[2])
    assert host.squared[0, 2] <= bound


# -- a gene with fewer quartets than N --------------------------------------------

@pytest.fixture
def synthetic(monkeypatch):
    """The three synthetic genes on an ungated quartet chart, floor four."""
    monkeypatch.setattr(anchor_triangle_module, "QUARTET_MIN_TAXA", 4)
    tt = TaxonTable()
    alns = [load_alignment(str(SYNTHETIC_2D / f"gene{g}.fasta"), tt) for g in "ABC"]
    trees = [nj_tree(a, tt) for a in alns]
    return tt, alns, trees, ungated_chart(QuartetMetric.from_anchors(trees), *trees)


@needs_synthetic
def test_every_quartet_is_used_once_when_fewer_exist_than_n(synthetic):
    from hifuku.gpu_walk import evaluate_gpu, walk_gpu
    from hifuku.walk_state import canon_leaf_names, tree_from_state
    from hifuku.wgsl.xoroshiro import initial_states
    tt, alns, trees, chart = synthetic
    placement = QuartetPlacement.for_gene(chart, trees[0], tt, ARCHIVE_CELL,
                                          n=QUARTET_N)
    quartets = placement.table.quartets
    assert quartets.shape[0] == math.comb(8, 4) < placement.n
    assert len({tuple(r) for r in quartets.tolist()}) == quartets.shape[0]
    result = walk_gpu([trees[0]] * 8, initial_states(8, 2), 4, *trees, alns[0], jc69(),
                      chart, tt, ArchiveParams(), placement=placement)
    n_nodes = result.parents.shape[1] // 4
    names = canon_leaf_names(trees[0], tt)
    candidates = [tree_from_state(row, names, n_nodes, (n_nodes + 1) // 2, tt)
                  for row in result.state.reshape(-1, 4 * n_nodes)]
    got = evaluate_gpu(candidates, *trees, alns[0], jc69(), chart, tt,
                       placement=placement, detail=True)
    small = QuartetPlacement(triangle=placement.triangle, table=placement.table,
                             n=quartets.shape[0])
    assert_matches_host(small, candidates, got.squared, got.place)


# -- the survey -------------------------------------------------------------------

@needs_synthetic
def test_cuda_quartet_survey_is_deterministic(synthetic):
    from hifuku.gpu_walk import run_archive_gpu
    tt, alns, trees, chart = synthetic
    runs = [run_archive_gpu(*trees, alns[0], jc69(), [trees[0]], chart, tt,
                            n_iters=2048, seed=3, halt=False, n_walkers=32,
                            walk_steps=4, checkpoint_every=512)
            for _ in range(2)]
    assert runs[0].archive.n_filled > 1
    assert elite_digest(runs[0].archive) == elite_digest(runs[1].archive)


@needs_markers
def test_cuda_quartet_survey_on_the_markers(markers):
    """A short survey of the primase marker places each elite within the
    bound of the host reading of its tree."""
    from hifuku.anchor_triangle import quartet_sample_size
    from hifuku.gpu_walk import run_archive_gpu
    s = markers
    result = run_archive_gpu(*s["trees"], s["alns"][2], s["model"], [s["trees"][2]],
                             s["chart"], s["tt"], n_iters=8192, seed=4, halt=False,
                             n_walkers=64, walk_steps=4, checkpoint_every=2048)
    n = quartet_sample_size(ARCHIVE_CELL, s["chart"], s["trees"][2], s["tt"],
                            warn=False)
    assert result.quartet_n == n == s["placement"].n
    archive = result.archive
    assert archive.n_filled > 10
    keys = sorted(archive.keys)
    trees = [archive.tree_at(key) for key in keys]
    for tree in trees:
        _set_global_leaf_indices(tree, s["tt"])
    metric = s["placement"].triangle.tree_metric
    squared = [metric.anchor_distances(t, s["placement"].table) ** 2 for t in trees]
    place = [(archive.elites[key].z, *archive.elites[key].lam) for key in keys]
    assert_matches_host(s["placement"], trees, squared, place)


def test_the_quartet_kernels_do_not_use_fastmath():
    """The float32 bound holds for the CUDA functions without fastmath."""
    from hifuku.constants import _N_AA, _N_DNA
    from hifuku.gpu_walk import _eval_kernel_for, _walk_kernel_for
    from hifuku.metric import quartet_device as qd
    for n_states in (_N_DNA, _N_AA):
        for kernel in (_walk_kernel_for(n_states, True),
                       _eval_kernel_for(n_states, True)):
            assert not kernel.targetoptions.get("fastmath", False)
    for function in (qd.quartet_squared_distances_device,
                     qd.quartet_column_pass_device, qd.quartet_column_device,
                     qd.jsd_device, qd._term, qd._climb_step):
        assert not function.targetoptions.get("fastmath", False)
