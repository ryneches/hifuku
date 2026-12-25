"""Tests for the quartet path of the WGSL walk.

Under the quartet metric, the WGSL walk places each step's tree with the
quartet columns of the tree on the placement sample of the gene.  A column
dispatch (quartet.wgsl) writes the topology, the central length and the
total length of each quartet.  The placement dispatch then adds s_T and the
divergences against the three anchors, and places the tree.  The numba host
path (:class:`hifuku.cpu_backend.QuartetPlacement`) is the oracle.  The
device computes in float32, so a device reading and the host reading agree
within the sum of their two rounding bounds (:mod:`hifuku.precision`).  The
depth of the float32 reduction comes from the sample size N_g and the
workgroup size.  The topology of each quartet must be equal.

The synthetic-2d genes have eight taxa.  The tests on those genes set the
placement floor to four and build the chart without the pair gate, as
``tests/test_quartet_survey.py`` does.
"""
from __future__ import annotations

import hashlib
import math
import re
import warnings

import numpy as np
import pytest

import hifuku.anchor_triangle as anchor_triangle_module
from hifuku.alignment import load_alignment
from hifuku.archive import _set_global_leaf_indices
from hifuku.constants import (ARCHIVE_CELL, ARCHIVE_GPU_EXTENT, QUARTET_N,
                              WGSL_WORKGROUP_SIZE)
from hifuku.cpu_backend import QuartetPlacement
from hifuku.metric import QuartetMetric
from hifuku.metric.quartet import AnchorTable, quartet_columns
from hifuku.nj import nj_tree
from hifuku.params import ArchiveParams
from hifuku.precision import (UNIT_ROUNDOFF, quartet_distance_error, quartet_lambda_error,
                              quartet_squared_distance_error)
from hifuku.precision.bounds import _gamma
from hifuku.substitution import jc69, lg
from hifuku.synthetic_trees import ordered_random_newick
from hifuku.taxa import TaxonTable
from hifuku.tree_io import read_tree
from hifuku.walk_state import canon_leaf_names, canonical_flat, flatten_host, relabel_to

from tests.fixture_inputs import NCLDV_MARKERS, SYNTHETIC_2D
from tests.test_quartet_metric import scaled
from tests.test_quartet_survey import ungated_chart
from tests.wgsl_support import needs_device

pytestmark = needs_device

needs_synthetic = pytest.mark.skipif(not (SYNTHETIC_2D / "geneA.fasta").exists(),
                                     reason="synthetic dataset absent")
needs_markers = pytest.mark.skipif(not (NCLDV_MARKERS / "capsid.faa").exists(),
                                   reason="NCLDV marker fixtures absent")

#: The marker genes of the chart.  The gene of the survey is the last one,
#: so its neighbor-joining tree is also anchor 3.
MARKER_GENES = ("dnapol", "rnapol1", "primase")
#: Every move kind, so that the walk changes the topology and the lengths.
EVERY = dict(p_move_spr=0.3, p_move_nni=0.3, p_move_slide=0.2, p_move_scale=0.2)


def elite_digest(archive) -> str:
    """The first 16 hex digits of a SHA-256 over every elite, in key order."""
    h = hashlib.sha256()
    for key in sorted(archive.keys):
        elite = archive.elites[key]
        h.update(repr((key, elite.logL, elite.z, elite.lam)).encode())
        h.update(archive.tree_at(key).as_newick().encode())
    return h.hexdigest()[:16]


def wgsl_survey(ctx, **overrides):
    """A short survey of ``ctx`` on the WGSL engine."""
    from hifuku.driver import run_survey
    from hifuku.wgsl.backend import WgslBackend
    base = dict(cell=0.02, n_iters=2048, seed=7, n_walkers=32, walk_steps=4,
                checkpoint_every=512, halt=False, force_full_run=True)
    base.update(overrides)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run_survey(WgslBackend(), ctx, ArchiveParams(**base), monitor=False)


# -- the bounds -------------------------------------------------------------------

def path_edges(*trees) -> int:
    """An upper bound on the edges that one central or pendant length sums."""
    return max(t.n_nodes for t in trees) - 1


def placement_edges(placement, tree) -> int:
    """``path_edges`` over a tree and the three anchors of a placement."""
    tri = placement.triangle
    return path_edges(tree, tri.r1, tri.r2, tri.r3)


def sample_size(placement) -> int:
    """N, the quartets of the sample: N_g, or fewer when the taxa give fewer."""
    return int(placement.table.quartets.shape[0])


def distance_bound(placement, tree, d) -> float:
    """The sum of the float32 device bound and the float64 host bound on d.

    ``d`` is the host reading.  The float32 bound takes the host reading plus
    its own bound, which is an upper bound on the exact d.
    """
    n, rho = sample_size(placement), placement.triangle.tree_metric.rho
    e = placement_edges(placement, tree)
    host = quartet_distance_error(n, "float64", d, e, rho)
    return (quartet_distance_error(n, "float32", d + host, e, rho,
                                   threads=WGSL_WORKGROUP_SIZE) + host)


def lambda_bound(placement, tree, squared) -> float:
    """The sum of the float32 device bound, with the float-float closed form
    of the WGSL placement, and the float64 host bound on a coordinate."""
    n, rho = sample_size(placement), placement.triangle.tree_metric.rho
    e = placement_edges(placement, tree)
    tri = placement.triangle
    return (quartet_lambda_error(squared, tri, n, "float32", e, rho,
                                 placement="float-float", threads=WGSL_WORKGROUP_SIZE)
            + quartet_lambda_error(squared, tri, n, "float64", e, rho))


def assert_matches_host(placement, trees, squared, lam):
    """Each device reading is within the bounds of the host reading.

    ``squared`` is ``(M, 3)`` or None, and ``lam`` is ``(M, 2)``.
    """
    metric = placement.triangle.tree_metric
    for m, tree in enumerate(trees):
        want = metric.anchor_distances(tree, placement.table)
        if squared is not None:
            for a in range(3):
                got = math.sqrt(squared[m][a])
                assert abs(got - want[a]) <= distance_bound(placement, tree, want[a]), (m, a)
        h1, h2, _hz = placement.locate(tree)
        bound = lambda_bound(placement, tree, want * want)
        assert abs(lam[m][0] - h1) <= bound, (m, lam[m][0], h1, bound)
        assert abs(lam[m][1] - h2) <= bound, (m, lam[m][1], h2, bound)


def assert_columns_match(tree, quartets, columns, m):
    """The topology is equal, and each length is within the bound of a sum
    of the same edges in float32 and in float64."""
    want_top, want_c, want_p = quartet_columns(tree, quartets)
    assert np.array_equal(columns.topology[m], want_top)
    k = path_edges(tree)
    rel = _gamma(k, UNIT_ROUNDOFF["float32"]) + _gamma(k, UNIT_ROUNDOFF["float64"])
    assert np.all(np.abs(columns.central[m] - want_c) <= rel * want_c)
    want_t = want_c + want_p
    assert np.all(np.abs(columns.total[m] - want_t) <= rel * want_t)


# -- the fixtures -----------------------------------------------------------------

def walker_states(trees, tt):
    """Each tree in the leaf order of the first, in canonical form, with
    float32 lengths; return the states and the canonical trees."""
    for t in trees:
        _set_global_leaf_indices(t, tt)
    canon = canon_leaf_names(trees[0], tt)
    ctrees = [relabel_to(t, canon, tt) for t in trees]
    for t in ctrees:
        _set_global_leaf_indices(t, tt)
        # Every engine reads the walker's float32 lengths, as the flat state
        # holds them; the host reads the tree, so it gets the same values.
        t.edge_len[:] = t.edge_len.astype(np.float32).astype(np.float64)
    states = np.stack([canonical_flat(flatten_host(t.parent, t.left_child, t.right_child,
                                                   np.where(np.isfinite(t.edge_len),
                                                            t.edge_len, 0.0), t.n_nodes),
                                      t.n_nodes, t.n_leaves) for t in ctrees])
    return states, ctrees


def random_trees(gene, tt, n, seed):
    """The gene tree and ``n`` random trees on its taxa."""
    rng = np.random.default_rng(seed)
    labels = list(gene.leaf_labels)
    return [gene] + [read_tree(ordered_random_newick(labels, rng), tt, from_string=True)
                     for _ in range(n)]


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


def quartet_chart(s, trees, placement=None):
    """The WGSL chart data of the placement, in the leaf order of ``trees``."""
    from hifuku.wgsl.placement import quartet_chart_data
    states, ctrees = walker_states(trees, s["tt"])
    chart = quartet_chart_data(ctrees[0], placement or s["placement"])
    return states, ctrees, chart


@pytest.fixture
def synthetic(monkeypatch):
    """The three synthetic genes on an ungated quartet chart, floor four."""
    monkeypatch.setattr(anchor_triangle_module, "QUARTET_MIN_TAXA", 4)
    tt = TaxonTable()
    alns = [load_alignment(str(SYNTHETIC_2D / f"gene{g}.fasta"), tt) for g in "ABC"]
    trees = [nj_tree(a, tt) for a in alns]
    return tt, alns, trees, ungated_chart(QuartetMetric.from_anchors(trees), *trees)


# -- the branch-score walk ------------------------------------------------------

#: The digest of the elites of the WGSL survey of
#: test_wgsl_branch_score_survey_does_not_change, by adapter, recorded from
#: the code before the WGSL quartet path existed.  The log-likelihoods come
#: from the device in float32, and WGSL lets exp, log and division round
#: differently on each device, so each digest holds for its adapter only.
#: The keys are the text of :func:`hifuku.wgsl.device.adapter_summary`.
#: The llvmpipe key is the Mesa 25.2 driver of Ubuntu 24.04 on aarch64, the
#: device of the Linux CI runner.
WGSL_BRANCH_SCORE_SURVEY_DIGEST = {
    "NVIDIA GB10 (Vulkan, IntegratedGPU)": "2fa26698bb379077",
    "llvmpipe (LLVM 20.1.2, 128 bits) (Vulkan, CPU)": "bdb657e89c6a8308",
}


@needs_synthetic
def test_wgsl_branch_score_survey_does_not_change(ctx):
    """A short WGSL branch-score survey gives the elites it gave before the
    quartet path, on an adapter with a recorded digest."""
    from hifuku.wgsl.device import adapter_summary
    result = wgsl_survey(ctx)
    assert result.archive.n_filled > 10
    got = elite_digest(result.archive)
    adapter = adapter_summary()
    if adapter not in WGSL_BRANCH_SCORE_SURVEY_DIGEST:
        pytest.skip(f"no digest is recorded for the adapter {adapter!r}; "
                    f"it gives {got!r}")
    assert got == WGSL_BRANCH_SCORE_SURVEY_DIGEST[adapter]


def test_chart_data_needs_the_placement_of_the_gene_for_a_quartet_chart(three_gene_anchors):
    from hifuku.wgsl.placement import chart_data
    s = three_gene_anchors
    chart = ungated_chart(QuartetMetric(k=2.5), s["r1"], s["r2"], s["r3"])
    with pytest.raises(ValueError, match="QuartetPlacement"):
        chart_data(s["r1"], (s["r1"], s["r2"], s["r3"]), chart)


# -- the columns ------------------------------------------------------------------

@needs_markers
def test_device_columns_equal_the_host_columns(markers):
    from hifuku.wgsl.placement import walker_columns
    s = markers
    states, ctrees, chart = quartet_chart(s, random_trees(s["trees"][2], s["tt"], 7, 1))
    columns = walker_columns(states, chart)
    quartets = s["placement"].table.quartets
    for m, tree in enumerate(ctrees):
        assert_columns_match(tree, quartets, columns, m)


# -- the distances and the positions ----------------------------------------------

@needs_markers
@pytest.mark.usefixtures("each_arithmetic")
@pytest.mark.parametrize("rho", [0.0, 0.3])
def test_device_distances_and_positions_are_within_the_bound(markers, rho):
    from hifuku.wgsl.placement import walker_placement
    s = markers
    placement = s["placement"]
    if rho:
        metric = QuartetMetric(k=s["chart"].tree_metric.k, rho=rho)
        chart = ungated_chart(metric, *s["trees"])
        placement = QuartetPlacement.for_gene(chart, s["trees"][2], s["tt"],
                                              ARCHIVE_CELL, n=placement.n)
    states, ctrees, chart = quartet_chart(s, random_trees(s["trees"][2], s["tt"], 15, 2),
                                          placement)
    got = walker_placement(states, chart)
    assert_matches_host(placement, ctrees, got.s2,
                        np.stack([got.lambda1, got.lambda2], axis=1))


def quartet_walk(s, n_walkers=16, K=6, seed=3, mix=EVERY, incremental=True):
    """One WGSL walk pass on the quartet chart from the gene tree, and its
    candidates, each as a tree."""
    from hifuku.walk_state import device_grid, tree_from_state
    from hifuku.wgsl.archive import WgslArchive
    from hifuku.wgsl.walk import WgslWalk
    from hifuku.wgsl.xoroshiro import initial_states
    M = n_walkers
    parents, ctrees = walker_states([s["trees"][2]] * M, s["tt"])
    walk_tree = ctrees[0]
    _n_off, _n_side, _lo, sink = device_grid(ARCHIVE_CELL, 0.0, ARCHIVE_GPU_EXTENT)
    arch = WgslArchive(n_niche=sink + 1, capacity=M + M * K + 8,
                       state_dim=parents.shape[1], n_cand=max(M * K, M))
    # The parents go to niches of the first row, which no walker reaches.
    arch.place_candidates(np.arange(M, dtype=np.int32), np.full(M, -5000.0, np.float32),
                          parents, np.zeros((M, 3)), sink=sink)
    by_niche = dict(zip(arch.read("niche", 0, M).tolist(), range(M)))
    slots = np.array([by_niche[m] for m in range(M)], dtype=np.int32)
    walk = WgslWalk(arch, walk_tree, tuple(s["trees"]), s["chart"], s["alns"][2],
                    s["model"], ArchiveParams(**mix), M, K, ARCHIVE_CELL, 0.0,
                    ARCHIVE_GPU_EXTENT, placement=s["placement"], incremental=incremental)
    walk.set_rng(initial_states(M, seed))
    walk.run_pass(slots, np.arange(M, dtype=np.int32))
    got = walk.candidates()
    names = list(walk_tree.names[:walk_tree.n_leaves])
    N = walk_tree.n_nodes
    trees = [tree_from_state(row, names, N, walk_tree.n_leaves, s["tt"])
             for row in got["state"].reshape(-1, 4 * N)]
    for t in trees:
        _set_global_leaf_indices(t, s["tt"])
    arch.resident.release()
    return got, trees


@needs_markers
def test_each_walk_step_is_placed_within_the_bound(markers):
    """The walk places the tree of each step after its move, so a stale
    post-order after a move would show here.

    The walk does not return its squared distances, so this test checks only
    the coordinates.  The host distances set the bound on the coordinates.
    """
    got, trees = quartet_walk(markers, n_walkers=24, K=8, seed=5)
    assert set(np.unique(got["move"])) == {0, 1, 2, 3}
    assert_matches_host(markers["placement"], trees, None, got["lam"].reshape(-1, 2))


@needs_markers
def test_the_incremental_walk_places_as_the_full_walk(markers):
    """The incremental peel skips clean nodes after the first step of a pass,
    and the column dispatch reads the whole tree at every step, so both walks
    give the same candidates, bit for bit."""
    full, _ = quartet_walk(markers, n_walkers=8, K=6, seed=11, incremental=False)
    part, _ = quartet_walk(markers, n_walkers=8, K=6, seed=11)
    for name in ("state", "lam", "z", "niche", "fitness"):
        assert np.array_equal(full[name], part[name]), name


@needs_markers
def test_the_walk_and_the_placement_kernels_read_a_tree_alike(markers):
    """A candidate read again by the placement functions gets the same
    coordinates, bit for bit, because the walk runs the same dispatches."""
    from hifuku.wgsl.placement import walker_placement
    got, trees = quartet_walk(markers, n_walkers=8, K=4)
    states, _ctrees, chart = quartet_chart(markers, trees)
    again = walker_placement(states, chart)
    lam = got["lam"].reshape(-1, 2)
    assert np.array_equal(again.lambda1, lam[:, 0])
    assert np.array_equal(again.lambda2, lam[:, 1])


# -- the storage buffers ----------------------------------------------------------

#: The storage buffers that a browser allows for each shader stage by default.
BROWSER_STORAGE_BUFFERS = 8


def storage_buffers(source: str) -> int:
    """The storage buffers that a kernel source declares, in every group."""
    return len(re.findall(r"var\s*<\s*storage\b", source))


@needs_markers
def test_each_quartet_walk_kernel_binds_at_most_eight_storage_buffers(markers):
    from hifuku.wgsl.archive import WgslArchive
    from hifuku.wgsl.walk import WgslWalk
    s = markers
    parents, ctrees = walker_states([s["trees"][2]] * 4, s["tt"])
    arch = WgslArchive(n_niche=8, capacity=64, state_dim=parents.shape[1], n_cand=16)
    walk = WgslWalk(arch, ctrees[0], tuple(s["trees"]), s["chart"], s["alns"][2],
                    s["model"], ArchiveParams(**EVERY), 4, 4, ARCHIVE_CELL, 0.0,
                    ARCHIVE_GPU_EXTENT, placement=s["placement"])
    counts = {name: storage_buffers(code) for name, code in walk._stage.items()}
    counts.update({name: storage_buffers(code) for name, code in walk._glue.items()})
    arch.resident.release()
    assert counts["columns"] == 4
    # The quartet placement binds the tables, the columns and the output, and
    # the float-float runtime zero when the arithmetic reads it.
    assert counts["placement"] in (3, 4)
    assert max(counts.values()) <= BROWSER_STORAGE_BUFFERS, counts


# -- a gene with fewer quartets than N --------------------------------------------

@needs_synthetic
def test_every_quartet_is_used_once_when_fewer_exist_than_n(synthetic):
    from hifuku.wgsl.placement import quartet_chart_data, walker_placement
    tt, _alns, trees, chart = synthetic
    placement = QuartetPlacement.for_gene(chart, trees[0], tt, ARCHIVE_CELL, n=QUARTET_N)
    quartets = placement.table.quartets
    assert quartets.shape[0] == math.comb(8, 4) < placement.n
    assert len({tuple(r) for r in quartets.tolist()}) == quartets.shape[0]
    states, ctrees = walker_states(random_trees(trees[0], tt, 15, 4), tt)
    data = quartet_chart_data(ctrees[0], placement)
    assert data.quartet.n == quartets.shape[0]
    got = walker_placement(states, data)
    assert_matches_host(placement, ctrees, got.s2,
                        np.stack([got.lambda1, got.lambda2], axis=1))


# -- a global rescaling -----------------------------------------------------------

def device_scaled_lengths(chart, central, s):
    """x = (k / s) c of each column, by the device function of the
    placement dispatch."""
    from hifuku.wgsl.device import run_kernel
    from hifuku.wgsl.library import sections
    from hifuku.wgsl.placement import quartet_constants
    n = central.size
    source = (quartet_constants(chart.quartet) + sections("quartet")["divergence"] + f"""
@group(0) @binding(0) var<storage, read> central: array<f32>;
@group(0) @binding(1) var<storage, read> mean: array<f32>;
@group(0) @binding(2) var<storage, read_write> x: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    if (id.x < {n}u) {{ x[id.x] = length_scale(mean[0]) * central[id.x]; }}
}}
""")
    raw = run_kernel(source, [np.ascontiguousarray(central, np.float32),
                              np.array([s], np.float32)], 4 * n, -(-n // 64))
    return np.frombuffer(raw, dtype=np.float32).copy()


@needs_markers
def test_a_tree_and_its_rescaled_copy_are_at_distance_zero(markers):
    """The device reads a tree T, and 2T, 0.25T and 2.5T, against the anchor
    table that the device reads from T itself.  The exact distance of each
    copy is 0.  For 2T and 0.25T every float32 length scales exactly, but
    WGSL allows a division error of 2.5 ULP, so a device need not give
    k / (2s) == (k / s) / 2.  Each distance, including that of T and that of
    2.5T, whose lengths round, is within the float32 bound of 0 for two
    device readings."""
    from hifuku.wgsl.placement import (quartet_chart_data, walker_columns,
                                       walker_placement)
    s = markers
    gene, placement = s["trees"][2], s["placement"]
    trees = [scaled(gene, f) for f in (1.0, 2.0, 0.25, 2.5)]
    states, ctrees = walker_states(trees, s["tt"])
    host_chart = quartet_chart_data(ctrees[0], placement)
    columns = walker_columns(states[:1], host_chart)
    mean = walker_placement(states[:1], host_chart).mean_length[0]
    x = device_scaled_lengths(host_chart, columns.central[0], mean)
    n = sample_size(placement)
    own = AnchorTable(quartets=placement.table.quartets,
                      topology=np.repeat(columns.topology, 3, axis=0).astype(np.int8),
                      x=np.repeat(x[None], 3, axis=0).astype(np.float64),
                      s=np.full(3, float(mean)))
    device_table = QuartetPlacement(triangle=placement.triangle, table=own, n=n)
    got = walker_placement(states, quartet_chart_data(ctrees[0], device_table))
    # The float32 bound covers a second tree read on the device.  It also
    # covers T against its own terms: the table holds x from one kernel, the
    # placement dispatch computes x and the divergences in another, and WGSL
    # lets a compiler round division and exp differently in each (Mesa
    # llvmpipe gives a nonzero distance).  Only where the two kernels agree
    # in every bit is that distance exactly 0.
    e = placement_edges(placement, gene)
    bound = quartet_squared_distance_error(n, "float32", 0.0, e,
                                           threads=WGSL_WORKGROUP_SIZE)
    assert np.all(got.s2 <= bound)
    # Against the host table, the exact distance of each copy to anchor 3,
    # which is T, is 0, so each device reading is within the float32 bound
    # of 0.
    host = walker_placement(states, host_chart)
    assert np.all(host.s2[:, 2] <= bound)


# -- determinism ------------------------------------------------------------------

@needs_markers
def test_two_runs_give_the_same_bits(markers):
    from hifuku.wgsl.placement import walker_placement
    s = markers
    first, _ = quartet_walk(s, n_walkers=8, K=4, seed=9)
    second, trees = quartet_walk(s, n_walkers=8, K=4, seed=9)
    for name in ("state", "lam", "z", "niche", "fitness"):
        assert np.array_equal(first[name], second[name]), name
    states, _ctrees, chart = quartet_chart(s, trees)
    runs = [walker_placement(states, chart) for _ in range(2)]
    assert np.array_equal(runs[0].s2, runs[1].s2)
    assert np.array_equal(runs[0].mean_length, runs[1].mean_length)


# -- the survey -------------------------------------------------------------------

def quartet_context(tt, alns, trees, chart, gene):
    from hifuku.backend import RunContext
    return RunContext(anchors=tuple(trees), alignment=alns[gene],
                      model=lg() if alns[gene].seq_type == "AA" else jc69(),
                      start_trees=[trees[gene]], triangle=chart, taxon_table=tt)


@needs_synthetic
def test_wgsl_quartet_survey_is_deterministic(synthetic):
    tt, alns, trees, chart = synthetic
    ctx = quartet_context(tt, alns, trees, chart, 0)
    runs = [wgsl_survey(ctx, seed=3) for _ in range(2)]
    assert runs[0].archive.n_filled > 1
    assert elite_digest(runs[0].archive) == elite_digest(runs[1].archive)


@needs_markers
@pytest.mark.parametrize("n_iters, checkpoint_every", [
    pytest.param(2048, 512, id="short"),
    pytest.param(8192, 2048, id="full", marks=pytest.mark.quartet_full),
])
def test_wgsl_quartet_survey_on_the_markers(markers, n_iters, checkpoint_every):
    """A short survey of the primase marker places each elite within the
    bound of the host reading of its tree.  The walker count is 64, or as
    many as one storage binding of the device holds: 64 walkers on this
    protein gene need more than the 128 MiB that Mesa llvmpipe grants.

    The short survey gives more than 10 elites.  The full survey, in the
    group quartet_full, gives more elites through the same kernels."""
    from hifuku.anchor_triangle import quartet_sample_size
    from hifuku.wgsl.backend import _walker_bytes
    from hifuku.wgsl.device import storage_limit
    s = markers
    ctx = quartet_context(s["tt"], s["alns"], s["trees"], s["chart"], 2)
    walk_steps = 4
    per_walker = max(_walker_bytes(ctx, walk_steps).values())
    n_walkers = min(64, storage_limit() // per_walker)
    result = wgsl_survey(ctx, n_iters=n_iters, seed=4, n_walkers=n_walkers,
                         walk_steps=walk_steps, checkpoint_every=checkpoint_every)
    n = quartet_sample_size(ARCHIVE_CELL, s["chart"], s["trees"][2], s["tt"], warn=False)
    assert result.quartet_n == n == s["placement"].n
    archive = result.archive
    assert archive.n_filled > 10
    keys = sorted(archive.keys)
    trees = [archive.tree_at(key) for key in keys]
    for tree in trees:
        _set_global_leaf_indices(tree, s["tt"])
    assert_matches_host(s["placement"], trees, None,
                        [archive.elites[key].lam for key in keys])
