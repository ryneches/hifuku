"""Tests for the host survey, the cell rule and the command line under the
quartet metric.

The host backend places each walker on the placement sample of the gene.  It
computes the anchor distances and the terms of the three anchors on that
sample once, when it prepares the survey.  A walk step then reads the quartet
columns of the walker only.  The position must be the position that
``locate_tree`` gives with the anchor distances on the placement taxa of the
gene, bit for bit.

The synthetic-2d genes have eight taxa, which is below the placement floor
``QUARTET_MIN_TAXA`` and gives a quality floor above one for each anchor
pair.  The survey tests on those genes set the floor to four and build the
chart with the plain constructor, without the pair gate.  They test the
survey machinery, not the chart.
"""
from __future__ import annotations

import contextlib
import io
import itertools
import math
import warnings
from pathlib import Path

import numpy as np
import pytest

import hifuku.anchor_triangle as anchor_triangle_module
from hifuku.alignment import load_alignment
from hifuku.anchor_triangle import (AnchorTriangle, QuartetCellWarning,
                                    anchors_on_placement_taxa,
                                    embed_anchor_triangle,
                                    quartet_position_error,
                                    quartet_position_spread,
                                    quartet_sample_bounds,
                                    quartet_sample_floor,
                                    quartet_sample_for_cell,
                                    quartet_sample_size,
                                    quartet_second_order_spread, resonant_cell)
from hifuku.archive import _set_global_leaf_indices, locate_tree, run_archive
from hifuku.backend import RunContext
from hifuku.constants import (ARCHIVE_CELL, QUARTET_N,
                              QUARTET_SECOND_ORDER_TOLERANCE)
from hifuku.cpu_backend import CpuBackend
from hifuku.driver import fit_survey
from hifuku.metric import QuartetMetric, QuartetSample
from hifuku.nj import nj_tree
from hifuku.params import ArchiveParams
from hifuku.substitution import jc69
from hifuku.taxa import TaxonTable

from tests.fixture_inputs import NCLDV_MARKERS, SYNTHETIC_2D
from tests.scheduling import copy_of, shared_folder
from tests.test_quartet_metric import make_tree

needs_synthetic = pytest.mark.skipif(not (SYNTHETIC_2D / "geneA.fasta").exists(),
                                     reason="synthetic dataset absent")
needs_markers = pytest.mark.skipif(not (NCLDV_MARKERS / "capsid.faa").exists(),
                                   reason="NCLDV marker fixtures absent")


def ungated_chart(metric, r1, r2, r3):
    """A chart on three anchors from the plain constructor, without the gate."""
    d12, d13, d23 = (metric.distance(r1, r2), metric.distance(r1, r3),
                     metric.distance(r2, r3))
    P1, P2, P3 = embed_anchor_triangle(d12, d13, d23)
    dist = np.array([[0.0, d12, d13], [d12, 0.0, d23], [d13, d23, 0.0]])
    return AnchorTriangle(P1=P1, P2=P2, P3=P3, r1=r1, r2=r2, r3=r3,
                          dist=dist, qual=np.ones((3, 3)), metric=metric)


@pytest.fixture
def synthetic_quartet(monkeypatch):
    """The three synthetic genes on an ungated quartet chart, floor four."""
    monkeypatch.setattr(anchor_triangle_module, "QUARTET_MIN_TAXA", 4)
    tt = TaxonTable()
    alns = [load_alignment(str(SYNTHETIC_2D / f"gene{g}.fasta"), tt)
            for g in "ABC"]
    trees = [nj_tree(a, tt) for a in alns]
    metric = QuartetMetric.from_anchors(trees)
    return tt, alns, trees, ungated_chart(metric, *trees)


def elite_rows(archive):
    """Every elite as (key, logL, z, lam, newick), in key order."""
    return [(key, archive.elites[key].logL, archive.elites[key].z,
             archive.elites[key].lam, archive.tree_at(key).as_newick())
            for key in sorted(archive.keys)]


# -- the anchor table and the pair kernel ----------------------------------------

@pytest.fixture(scope="module")
def random_trees():
    rng = np.random.default_rng(5)
    table = TaxonTable()
    trees = [make_tree(32, rng, table) for _ in range(6)]
    return table, trees


@pytest.mark.parametrize("rho", [0.0, 0.3])
def test_anchor_distances_are_the_distances_bit_for_bit(random_trees, rho):
    _table, trees = random_trees
    metric = QuartetMetric(k=9.0, rho=rho).with_sample(
        QuartetSample(trees[0].global_leaf_indices[:32], n=2000))
    table = metric.anchor_table(trees[:3])
    for tree in trees[3:]:
        got = metric.anchor_distances(tree, table)
        want = [metric.distance(tree, a) for a in trees[:3]]
        assert got.tolist() == want


@pytest.mark.parametrize("rho", [0.0, 0.3])
def test_pair_distances_are_the_distances_bit_for_bit(random_trees, rho):
    _table, trees = random_trees
    metric = QuartetMetric(k=9.0, rho=rho).with_sample(
        QuartetSample(trees[0].global_leaf_indices[:32], n=2000))
    pairs = [(i, j) for i in range(6) for j in range(6) if i != j]
    got = metric.pair_distances(trees, pairs)
    want = [metric.distance(trees[i], trees[j]) for i, j in pairs]
    assert got.tolist() == want


def test_anchor_table_needs_a_fixed_sample(random_trees):
    _table, trees = random_trees
    with pytest.raises(ValueError, match="fixed sample"):
        QuartetMetric(k=9.0).anchor_table(trees[:3])


# -- the host survey ----------------------------------------------------------

@needs_synthetic
def test_quartet_survey_runs_and_is_deterministic(synthetic_quartet):
    tt, alns, trees, chart = synthetic_quartet
    runs = [run_archive(*trees, alns[0], jc69(), [trees[0]], chart, tt,
                        n_iters=600, seed=3, halt=False)
            for _ in range(2)]
    first, second = (elite_rows(r.archive) for r in runs)
    assert runs[0].archive.cell == ARCHIVE_CELL
    assert runs[0].archive.n_filled > 1
    assert first == second
    assert runs[0].quartet_n == runs[1].quartet_n > 0


@needs_synthetic
def test_survey_positions_are_those_of_locate_tree(synthetic_quartet):
    """Each elite sits where locate_tree puts it with the anchor distances on
    the placement taxa of the gene."""
    tt, alns, trees, chart = synthetic_quartet
    result = run_archive(*trees, alns[0], jc69(), [trees[0]], chart, tt,
                         n_iters=400, seed=4, halt=False)
    n = quartet_sample_size(ARCHIVE_CELL, chart, trees[0], tt)
    assert result.quartet_n == n
    triangle = anchors_on_placement_taxa(chart, trees[0], n=n)
    for key in result.archive.keys:
        elite = result.archive.elites[key]
        lam1, lam2, z = locate_tree(result.archive.tree_at(key), tt, triangle)
        assert (lam1, lam2) == elite.lam
        assert z == elite.z


@needs_synthetic
@pytest.mark.platform_pins
def test_branch_score_survey_does_not_change(three_gene_anchors):
    """A short branch-score survey gives the elites it gave before this metric.

    The digest was recorded from the code before the quartet backend existed.
    Each float is written to 12 significant digits.  Numba lowers exp and log
    to the libm of the platform, so the last bits of a log-likelihood can
    differ between machines, and the full repr is not stable.
    """
    import hashlib

    def rounded(v):
        if isinstance(v, tuple):
            return tuple(rounded(u) for u in v)
        if isinstance(v, float):
            return "nan" if math.isnan(v) else f"{v:.12g}"
        return v

    s = three_gene_anchors
    result = run_archive(s["r1"], s["r2"], s["r3"], s["alns"]["A"], jc69(),
                         [s["r1"]], s["triangle"], s["tt"], n_iters=2000,
                         seed=7, halt=False)
    h = hashlib.sha256()
    for key, logL, z, lam, newick in elite_rows(result.archive):
        h.update(repr(rounded((key, logL, z, lam))).encode())
        h.update(newick.encode())
    assert h.hexdigest()[:16] == BRANCH_SCORE_SURVEY_DIGEST


#: The digest of the elites of the survey of
#: test_branch_score_survey_does_not_change, before the quartet backend, with
#: each float to 12 significant digits.  The same digest comes from the code
#: at commit 96db0b6.
BRANCH_SCORE_SURVEY_DIGEST = "5a43088162912f5b"


@needs_synthetic
def test_a_gene_below_the_floor_is_refused_when_the_survey_prepares(monkeypatch):
    from hifuku.anchor_triangle import PlacementFloorError
    tt = TaxonTable()
    alns = [load_alignment(str(SYNTHETIC_2D / f"gene{g}.fasta"), tt)
            for g in "ABC"]
    trees = [nj_tree(a, tt) for a in alns]
    chart = ungated_chart(QuartetMetric.from_anchors(trees), *trees)
    with pytest.raises(PlacementFloorError):
        run_archive(*trees, alns[0], jc69(), [trees[0]], chart, tt,
                    n_iters=10, halt=False, cell=0.02)


@needs_synthetic
def test_a_survey_above_the_cap_warns_once(synthetic_quartet):
    """A chart metric with a cap of 30 quartets, below the 70 of the genes."""
    tt, alns, trees, chart = synthetic_quartet
    capped = ungated_chart(QuartetMetric(k=chart.tree_metric.k, n=30), *trees)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = run_archive(*trees, alns[0], jc69(), [trees[0]], capped, tt,
                             n_iters=200, seed=3, halt=False, cell=1e-5)
    cap_warnings = [w for w in caught
                    if issubclass(w.category, QuartetCellWarning)]
    assert len(cap_warnings) == 1
    assert "cap of 30" in str(cap_warnings[0].message)
    assert result.quartet_n == 30


@needs_synthetic
def test_quartet_survey_is_the_same_at_every_thread_count(synthetic_quartet):
    import numba
    tt, alns, trees, chart = synthetic_quartet
    if numba.config.NUMBA_NUM_THREADS < 2:
        pytest.skip("Numba has fewer than two threads here")
    # The suite runs each worker on one thread, so the test sets both counts
    # itself.
    threads = numba.get_num_threads()
    rows = []
    try:
        for count in (1, 2):
            numba.set_num_threads(count)
            result = run_archive(*trees, alns[0], jc69(), [trees[0]], chart,
                                 tt, n_iters=300, seed=5, halt=False)
            rows.append((result.quartet_n, elite_rows(result.archive)))
    finally:
        numba.set_num_threads(threads)
    assert all(r == rows[0] for r in rows)


def test_sample_size_is_the_same_at_every_thread_count(sampled_chart):
    """The pilot of 16,384 quartets runs in parallel kernels."""
    import numba
    table, trees, chart = sampled_chart
    threads = numba.get_num_threads()
    found = []
    try:
        for count in sorted({1, 2, threads}):
            numba.set_num_threads(count)
            bounds = quartet_sample_bounds(ARCHIVE_CELL, chart, trees[3], table)
            found.append((bounds.cell_n, bounds.floor_n,
                          bounds.spread.tobytes(), bounds.curvature.tobytes()))
    finally:
        numba.set_num_threads(threads)
    assert all(f == found[0] for f in found)


# -- the cell -------------------------------------------------------------------

@pytest.fixture(scope="module")
def sampled_chart():
    """A quartet chart on 40 taxa, whose quartets outnumber the sample."""
    rng = np.random.default_rng(23)
    table = TaxonTable()
    trees = [make_tree(40, rng, table, zero_fraction=0.0) for _ in range(4)]
    metric = QuartetMetric.from_anchors(trees[:3])
    return table, trees, ungated_chart(metric, *trees[:3])


def test_auto_cell_is_the_archive_cell(sampled_chart):
    table, trees, chart = sampled_chart
    assert resonant_cell(chart, trees[3], table) == ARCHIVE_CELL


def pilot_spread(chart, tree):
    """sigma_1 and sigma_2 on the pilot: the first QUARTET_N rows."""
    return quartet_position_spread(anchors_on_placement_taxa(chart, tree, n=QUARTET_N),
                                   tree)


@pytest.mark.parametrize("cell", [0.02, 0.05])
def test_sample_size_is_the_least_that_matches_the_cell(sampled_chart, cell):
    """At N_g the larger coordinate error is within the cell, at N_g - 1 not."""
    table, trees, chart = sampled_chart
    q = math.comb(40, 4)
    spread = float(np.max(pilot_spread(chart, trees[3])))
    n = quartet_sample_size(cell, chart, trees[3], table)
    bounds = quartet_sample_bounds(cell, chart, trees[3], table)
    assert bounds.n_quartets == q > QUARTET_N
    assert bounds.cell_n >= bounds.floor_n
    assert 1 < n < QUARTET_N
    assert quartet_position_error(n, q, spread) <= cell
    assert quartet_position_error(n - 1, q, spread) > cell


def test_sample_for_cell_agrees_with_the_closed_form():
    """The checked N is the rounded-up closed form Q B / (B + Q - 1)."""
    for q, spread, cell in ((91390, 0.9, 0.02), (70, 0.5, 0.1), (10 ** 9, 1.3, 0.001)):
        b = (spread / cell) ** 2
        want = min(q, math.ceil(q * b / (b + q - 1)))
        assert abs(quartet_sample_for_cell(cell, q, spread) - want) <= 1
    assert quartet_sample_for_cell(0.02, 91390, 0.0) == 1
    assert quartet_sample_for_cell(0.0, 91390, 0.5) == 91390


def test_sample_floor_is_the_least_at_which_the_first_order_holds(sampled_chart):
    """At the floor the second-order share is within the tolerance."""
    table, trees, chart = sampled_chart
    q = math.comb(40, 4)
    pilot = anchors_on_placement_taxa(chart, trees[3], n=QUARTET_N)
    spread = quartet_position_spread(pilot, trees[3])
    curvature = quartet_second_order_spread(pilot, trees[3])
    floor = quartet_sample_floor(q, spread, curvature, ARCHIVE_CELL)
    assert floor >= 1

    def share(n):
        f = math.sqrt((q - n) / (n * (q - 1)))
        return np.max(f * curvature / (2.0 * spread))

    assert share(floor) <= QUARTET_SECOND_ORDER_TOLERANCE
    if floor > 1:
        assert share(floor - 1) > QUARTET_SECOND_ORDER_TOLERANCE


def test_a_coordinate_without_first_order_spread_bounds_against_the_cell():
    """sigma_i = 0 gives no share; the second-order term is held to
    tolerance times the cell, not to every quartet."""
    q, cell, r = 91390, 0.02, 0.5
    floor = quartet_sample_floor(q, [0.0, 0.0], [r, 0.0], cell)
    assert 1 < floor < q

    def second_order(n):
        return 0.5 * (q - n) / (n * (q - 1)) * r

    assert second_order(floor) <= QUARTET_SECOND_ORDER_TOLERANCE * cell
    assert second_order(floor - 1) > QUARTET_SECOND_ORDER_TOLERANCE * cell
    assert quartet_sample_floor(q, [0.0, 0.0], [0.0, 0.0], cell) == 1


def test_a_wide_cell_gives_the_floor(sampled_chart):
    """A cell wider than the chart needs one quartet; the floor sets N_g."""
    table, trees, chart = sampled_chart
    bounds = quartet_sample_bounds(10.0, chart, trees[3], table)
    assert bounds.cell_n < bounds.floor_n
    assert quartet_sample_size(10.0, chart, trees[3], table) == bounds.floor_n


def test_few_quartets_give_every_quartet(monkeypatch):
    """When Q is at most the size the gene needs, N_g is Q."""
    monkeypatch.setattr(anchor_triangle_module, "QUARTET_MIN_TAXA", 4)
    rng = np.random.default_rng(29)
    table = TaxonTable()
    trees = [make_tree(10, rng, table, zero_fraction=0.0) for _ in range(4)]
    chart = ungated_chart(QuartetMetric.from_anchors(trees[:3]), *trees[:3])
    with warnings.catch_warnings():
        warnings.simplefilter("error", QuartetCellWarning)
        assert quartet_sample_size(1e-6, chart, trees[3], table) == math.comb(10, 4)


def test_a_gene_above_the_cap_gets_the_cap_and_a_warning(sampled_chart):
    table, trees, chart = sampled_chart
    cell = 1e-4
    q = math.comb(40, 4)
    needed = quartet_sample_for_cell(cell, q,
                                     float(np.max(pilot_spread(chart, trees[3]))))
    assert needed > QUARTET_N
    with pytest.warns(QuartetCellWarning) as caught:
        n = quartet_sample_size(cell, chart, trees[3], table,
                                gene_label="geneX", chart_label="chartY")
    assert n == QUARTET_N
    message = str(caught[0].message)
    assert f"N = {needed} quartets" in message
    assert "'geneX'" in message and "'chartY'" in message
    assert f"cap of {QUARTET_N}" in message


@needs_synthetic
def test_fit_then_run_in_segments_warns_once(synthetic_quartet):
    """fit_survey does not warn, the survey warns when it starts, and a
    segment that continues it does not warn again.  The warning names the
    chart by its label."""
    from hifuku.driver import run_survey
    tt, alns, trees, chart = synthetic_quartet
    capped = ungated_chart(QuartetMetric(k=chart.tree_metric.k, n=30), *trees)
    ctx = RunContext(anchors=tuple(trees), alignment=alns[0], model=jc69(),
                     start_trees=[trees[0]], triangle=capped, taxon_table=tt,
                     chart_label="A/B/C")
    backend = CpuBackend()
    asked = ArchiveParams.resolve(backend.caps.defaults,
                                  dict(cell=1e-5, n_iters=100, seed=3,
                                       halt=False))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fitted = fit_survey(backend, ctx, asked)
        first = run_survey(backend, ctx, fitted, monitor=False)
        run_survey(backend, ctx, fitted, monitor=False, resume=first.snapshot)
    cap_warnings = [str(w.message) for w in caught
                    if issubclass(w.category, QuartetCellWarning)]
    assert len(cap_warnings) == 1
    assert "chart 'A/B/C'" in cap_warnings[0]


def test_a_gene_within_the_cap_does_not_warn(sampled_chart):
    table, trees, chart = sampled_chart
    ctx = RunContext(anchors=tuple(trees[:3]), alignment=None, model=None,
                     start_trees=[trees[3]], triangle=chart, taxon_table=table)
    with warnings.catch_warnings():
        warnings.simplefilter("error", QuartetCellWarning)
        fit_survey(CpuBackend(), ctx, ArchiveParams(cell=ARCHIVE_CELL, n_iters=10))


def test_the_placement_sample_is_a_prefix_of_the_pilot(sampled_chart):
    """Samples of one taxon set are prefixes of each other, so the first N_g
    rows of the pilot are the placement sample."""
    table, trees, chart = sampled_chart
    n = quartet_sample_size(ARCHIVE_CELL, chart, trees[3], table)
    pilot = anchors_on_placement_taxa(chart, trees[3], n=QUARTET_N).tree_metric.sample
    placed = anchors_on_placement_taxa(chart, trees[3], n=n).tree_metric.sample
    assert len(placed) == n < len(pilot)
    assert np.array_equal(placed.quartets, pilot.quartets[:n])
    for size in (1, 7, 1000, n + 1):
        drawn = QuartetSample(pilot.taxa, n=size).quartets
        assert np.array_equal(drawn, pilot.quartets[:size])


def test_the_host_backend_places_on_the_first_rows(sampled_chart):
    table, trees, chart = sampled_chart
    from hifuku.cpu_backend import QuartetPlacement
    ctx = RunContext(anchors=tuple(trees[:3]), alignment=None, model=None,
                     start_trees=[trees[3]], triangle=chart, taxon_table=table)
    n = quartet_sample_size(ARCHIVE_CELL, chart, trees[3], table)
    placement = QuartetPlacement.build(ctx, ARCHIVE_CELL)
    assert placement.n == n
    pilot = anchors_on_placement_taxa(chart, trees[3], n=QUARTET_N).tree_metric.sample
    assert np.array_equal(placement.table.quartets, pilot.quartets[:n])
    import dataclasses
    fixed = QuartetPlacement.build(dataclasses.replace(ctx, quartet_n=123),
                                   ARCHIVE_CELL)
    assert fixed.n == 123 and len(fixed.table.quartets) == 123


def test_second_order_spread_predicts_the_residual_over_samples():
    """The second-order scale matches the part of the position that the first
    order leaves out.

    The population is every quartet of 20 taxa, so sigma_i and R_i are exact.
    For each salt, the residual is the position on the sample less the
    position on all quartets and the first-order term.  Its root mean square
    is predicted as (1/2) f^2 R_i.
    """
    from hifuku.anchor_triangle import barycentric, trilateration_arrays
    rng = np.random.default_rng(23)
    table = TaxonTable()
    trees = [make_tree(20, rng, table, zero_fraction=0.0) for _ in range(4)]
    metric = QuartetMetric.from_anchors(trees[:3])
    taxa = trees[0].global_leaf_indices[:20]
    q = math.comb(20, 4)
    population = metric.with_sample(QuartetSample(taxa, n=q))
    chart = ungated_chart(population, *trees[:3])
    tree = trees[3]
    curvature = quartet_second_order_spread(chart, tree)
    y = population.squared_distance_terms(tree, trees[:3])
    A_inv, M_inv, _rhs, _p3 = trilateration_arrays(chart)
    L = M_inv.reshape(2, 2) @ A_inv.reshape(2, 2)
    w = -(np.stack([y[1] - y[0], y[2] - y[0]], axis=1) @ L.T)
    row_of = {tuple(r): i for i, r in enumerate(population.sample.quartets)}
    at_all = np.array(barycentric(
        *[population.distance(tree, a) for a in trees[:3]], chart)[0][:2])
    observed = {}
    for n in (20, 80):
        residuals = []
        for salt in range(1, 201):
            sample = QuartetSample(taxa, n=n, salt=salt)
            on = metric.with_sample(sample)
            lam = np.array(barycentric(
                *[on.distance(tree, a) for a in trees[:3]], chart)[0][:2])
            rows = [row_of[tuple(r)] for r in sample.quartets]
            residuals.append(lam - at_all
                             - (w[rows].mean(axis=0) - w.mean(axis=0)))
        observed[n] = np.sqrt(np.mean(np.square(residuals), axis=0))
        predicted = 0.5 * (q - n) / (n * (q - 1)) * curvature
        assert np.all(observed[n] / predicted > 0.8)
        assert np.all(observed[n] / predicted < 1.25)
    # The residual scales as f^2, so it falls by the ratio of the two f^2.
    f2 = {n: (q - n) / (n * (q - 1)) for n in observed}
    scaling = (observed[20] / observed[80]) / (f2[20] / f2[80])
    assert np.all(scaling > 0.8) and np.all(scaling < 1.25)


def test_a_complete_sample_has_no_position_error():
    assert quartet_position_error(70, 70, 5.0) == 0.0


def test_position_spread_predicts_the_spread_over_samples(sampled_chart):
    """The first-order spread matches the spread of positions over samples.

    The anchor distances stay fixed and the sample of the distances of the
    tree changes with the salt.  The predicted standard deviation of each
    coordinate is sigma_i sqrt((Q - N) / (N (Q - 1))).
    """
    from hifuku.anchor_triangle import barycentric
    table, trees, chart = sampled_chart
    tree = trees[3]
    gene = anchors_on_placement_taxa(chart, tree)
    metric = gene.tree_metric
    n = 400
    q = math.comb(40, 4)
    predicted = (quartet_position_spread(gene, tree)
                 * math.sqrt((q - n) / (n * (q - 1))))
    positions = []
    for salt in range(1, 121):
        on = metric.with_sample(QuartetSample(metric.sample.taxa, n=n, salt=salt))
        d = [on.distance(tree, a) for a in (chart.r1, chart.r2, chart.r3)]
        lam, _z = barycentric(*d, gene)
        positions.append(lam[:2])
    observed = np.std(np.array(positions), axis=0, ddof=1)
    assert np.all(observed / predicted > 0.75)
    assert np.all(observed / predicted < 1.33)


# -- ordination ---------------------------------------------------------------

@pytest.fixture(scope="module")
def cloud():
    """Twelve trees on 30 taxa, and a quartet metric with a given k."""
    rng = np.random.default_rng(31)
    table = TaxonTable()
    trees = [make_tree(30, rng, table) for _ in range(12)]
    return table, trees, QuartetMetric(k=10.0, n=3000)


def direct_distance(metric, sample, t1, t2):
    return metric.with_sample(sample).distance(t1, t2)


def test_ordination_below_the_limit_computes_every_pair(cloud):
    from hifuku.ordination import distances, quartet_distances
    _table, trees, metric = cloud
    result = quartet_distances(trees, metric)
    assert result.direct.tolist() == list(range(12))
    assert result.sample.taxa == tuple(sorted(
        int(g) for g in trees[0].global_leaf_indices[:30]))
    for i in range(12):
        assert result.D[i, i] == 0.0
        for j in range(i + 1, 12):
            want = direct_distance(metric, result.sample, trees[i], trees[j])
            assert result.D[i, j] == want == result.D[j, i]
    assert np.array_equal(distances(trees, metric), result.D)


def test_ordination_above_the_limit_places_the_other_trees(cloud):
    from hifuku.ordination import quartet_distances
    _table, trees, metric = cloud
    with pytest.warns(UserWarning, match="tend to be smaller") as record:
        result = quartet_distances(trees, metric, max_pairs=40)
    direct = result.direct.tolist()
    m = len(direct)
    exact = m * (m - 1) // 2 + (12 - m) * m
    message = str(record[0].message)
    assert f"subset of {m} trees" in message and "The 12 trees" in message.capitalize()
    assert f"({100.0 * exact / 66:.1f}% of the pairs)" in message
    assert 2 <= m < 12
    assert m * (m - 1) // 2 + (12 - m) * m <= 40
    D = result.D
    assert np.array_equal(D, D.T) and np.all(np.isfinite(D))
    assert np.all(np.diag(D) == 0.0)
    for i in range(12):
        for j in range(12):
            if i != j and (i in direct or j in direct):
                assert D[i, j] == direct_distance(metric, result.sample,
                                                  trees[i], trees[j])


def test_ordination_refuses_a_limit_below_two_trees(cloud):
    from hifuku.ordination import quartet_distances
    _table, trees, metric = cloud
    with pytest.raises(ValueError, match="too small"):
        quartet_distances(trees, metric, max_pairs=5)


def test_ordination_within_the_limit_does_not_warn(cloud):
    from hifuku.ordination import quartet_distances
    _table, trees, metric = cloud
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        quartet_distances(trees, metric, max_pairs=66)


def test_ordination_of_trees_needs_a_metric(cloud):
    from hifuku.ordination import distances
    _table, trees, _metric = cloud
    with pytest.raises(ValueError, match="needs a metric"):
        distances(trees)


def test_ordination_samples_the_common_taxa_and_warns(cloud):
    from hifuku.ordination import quartet_distances
    table, trees, metric = cloud
    fewer = trees[1].restrict(list(trees[1].names[:27]))
    _set_global_leaf_indices(fewer, table)
    with pytest.warns(UserWarning, match="leaves out 3 taxa"):
        result = quartet_distances([trees[0], fewer, trees[2]], metric)
    assert len(result.sample.taxa) == 27


# -- the command line ----------------------------------------------------------

def _subparser(name):
    from hifuku.cli import build_parser
    return build_parser()._subparsers._group_actions[0].choices[name]


@pytest.mark.parametrize("command", ["charts", "run"])
def test_metric_flag_defaults_to_the_branch_score(command):
    action = next(a for a in _subparser(command)._actions
                  if "--metric" in a.option_strings)
    assert action.default == "branch_score"
    assert set(action.choices) == {"branch_score", "quartet"}


_NCLDV_GENES = ("capsid", "dnapol", "primase", "rnapol1")


def _ncldv_paths():
    return [str(NCLDV_MARKERS / f"{g}.faa") for g in _NCLDV_GENES]


@needs_markers
def test_charts_with_the_quartet_metric_records_it(tmp_path):
    from hifuku.cli import _load_pool, main
    from hifuku.framework import FrameworkSpec
    out = tmp_path / "f.toml"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        main(["charts", *_ncldv_paths(), "--out", str(out), "--model", "lg",
              "--metric", "quartet"])
        _tt, trees, _label = _load_pool(_ncldv_paths(), list(_NCLDV_GENES),
                                        "lg")
    spec = FrameworkSpec.from_toml(out)
    assert spec.metric == "quartet"
    assert spec.quartet_k == QuartetMetric.from_anchors(trees).k


def _quartet_survey_folder(tmp_path_factory) -> Path:
    """The folder of a short quartet survey of three marker genes, made once
    per suite run by ``hifuku run`` with the chart fidelity.  It holds the
    survey file ``s.h5`` and the text that the command printed, in
    ``stdout.txt`` and ``stderr.txt``.  A test must not write into it."""
    from hifuku.cli import main

    def build(folder):
        out, err = io.StringIO(), io.StringIO()
        with warnings.catch_warnings(), contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(err):
            warnings.simplefilter("ignore")
            main(["run", *_ncldv_paths()[:3], str(folder / "s.h5"), "--model", "lg",
                  "--metric", "quartet", "--device", "cpu", "--n-iters", "40",
                  "--no-halt"])
        (folder / "stdout.txt").write_text(out.getvalue())
        (folder / "stderr.txt").write_text(err.getvalue())

    return shared_folder(tmp_path_factory, "test_quartet_survey-quartet_survey_file", build)


@pytest.fixture
def quartet_survey_file(tmp_path_factory, tmp_path):
    """The survey file of :func:`_quartet_survey_folder`; each test gets its
    own copy of the file."""
    shared = _quartet_survey_folder(tmp_path_factory)
    return copy_of(shared / "s.h5", tmp_path / "s.h5")


@needs_markers
def test_run_with_the_quartet_metric_writes_a_quartet_survey(tmp_path_factory,
                                                             quartet_survey_file):
    """The run command prints the chart fidelity and the cost of the quartet
    distances, and writes a quartet survey that holds the fidelity of each
    record."""
    from hifuku.survey_io import Survey
    shared = _quartet_survey_folder(tmp_path_factory)
    printed_out = (shared / "stdout.txt").read_text()
    printed_err = (shared / "stderr.txt").read_text()
    assert "chart fidelity, against the exact tree distances" in printed_out
    # The cost is printed before the measurement.
    assert "quartet distances over" in printed_err
    survey = Survey.load(quartet_survey_file)
    assert survey.framework.metric == "quartet"
    records = [(run, rec) for run, rec in survey.records()]
    assert records and all(rec.archive.n_filled > 0 for _run, rec in records)
    assert all(rec.archive.cell == ARCHIVE_CELL for _run, rec in records)
    assert all(survey.fidelity_of(run, rec) is not None for run, rec in records)


@needs_markers
def test_inspect_names_the_pair_quality_of_the_quartet_metric(quartet_survey_file,
                                                              capsys):
    from hifuku.cli import main
    main(["inspect", str(quartet_survey_file)])
    text = capsys.readouterr().out
    assert "anchor quartet quality:" in text
    assert "B_frac" not in text


@needs_markers
def test_the_survey_stores_the_sample_of_each_gene(quartet_survey_file):
    from hifuku.survey_io import Survey
    survey = Survey.load(quartet_survey_file)
    framework = survey.framework
    records = [rec for _run, rec in survey.records()]
    assert records
    for rec in records:
        chart = framework.charts[rec.chart].triangle
        want = quartet_sample_size(rec.cell, chart,
                                   framework.alignment(rec.gene).nj_tree,
                                   framework.taxon_table, warn=False)
        assert rec.quartet_n == want
        assert 1 < want <= framework.quartet_n
        # The anchor distances on that sample put each stored elite where
        # the survey put it.
        triangle = framework.anchors_on_placement_taxa(rec.chart, rec.gene,
                                                       n=rec.quartet_n)
        for key in rec.archive.keys:
            lam1, lam2, _z = locate_tree(rec.archive.tree_at(key),
                                         framework.taxon_table, triangle)
            assert (lam1, lam2) == rec.archive.elites[key].lam


@needs_markers
def test_the_record_fidelity_reads_quartet_distances(quartet_survey_file):
    """The chart fidelity of a quartet record compares all its elites on one
    sample, so its distances are those of quartet_distances, bit for bit.
    The positions in the plane come from the anchor distances on the
    placement taxa of the gene, on its sample of N_g quartets, which placed
    the elites.  The record measure has the exact
    limit QUARTET_FIDELITY_EXACT_MAX by default; a small limit also checks
    the sampled path."""
    import dataclasses

    from hifuku.constants import FIDELITY_SAMPLE, QUARTET_FIDELITY_EXACT_MAX
    from hifuku.fidelity import distance_fidelity, measure_record
    from hifuku.ordination import quartet_distances
    from hifuku.survey_io import Survey
    survey = Survey.load(quartet_survey_file)
    limits = [(QUARTET_FIDELITY_EXACT_MAX, FIDELITY_SAMPLE, {}),
              (6, 5, dict(exact_max=6, sample=5))]
    for (_run, rec), (exact_max, sample, kwargs) in itertools.product(
            survey.records(), limits):
        archive = rec.archive
        trees = [archive.tree_at(key) for key in archive.elites]
        found = quartet_distances(trees, survey.metric)
        assert len(found.direct) == len(trees)
        D = found.D
        triangle = survey.framework.anchors_on_placement_taxa(rec.chart, rec.gene,
                                                              n=rec.quartet_n)
        x, y, _logL, z = archive.points(coords="cartesian", anchors=triangle)
        lam1, lam2, _logL, _z = archive.points(coords="barycentric")
        want = distance_fidelity(lambda p: D[p[:, 0], p[:, 1]],
                                 np.column_stack([x, y]), z,
                                 places=np.column_stack([lam1, lam2]),
                                 cell=archive.cell, seed=int(rec.seed),
                                 exact_max=exact_max, sample=sample,
                                 result_digest=rec.result_digest)
        got = measure_record(rec, survey.metric, survey.framework, **kwargs)
        # The anchor distances of the chart search, each on the taxa that its
        # anchor pair shares, give other positions.
        chart_x, chart_y, _logL, _z = archive.points(coords="cartesian")
        assert not np.array_equal(np.column_stack([x, y]),
                                  np.column_stack([chart_x, chart_y]))
        # NaN agrees with NaN: a short survey can hold too few elites for the
        # neighborhood measures.
        for a, b in zip(dataclasses.astuple(got), dataclasses.astuple(want)):
            assert a == b or (isinstance(a, float) and math.isnan(a) and math.isnan(b))


@needs_markers
def test_the_view_draws_the_tree_of_the_quartet_distances(quartet_survey_file):
    """The links of a quartet survey are the minimum spanning tree of the
    distances on the sample of the elites' shared taxa, bit for bit the
    distances that the chart fidelity reads.  The factor is finite, and the
    elites sit at the positions that the anchor distances on the placement
    taxa give."""
    pytest.importorskip("anywidget")
    from hifuku.fidelity import minimum_spanning_tree_of_distances, mst_extension
    from hifuku.ordination import cloud_sample
    from hifuku.survey_io import Survey
    from hifuku.widgets import SurveyView
    survey = Survey.load(quartet_survey_file)
    checked = 0
    for _run, rec in survey.records():
        archive = rec.archive
        keys = list(archive.elites)
        trees = [archive.tree_at(key) for key in keys]
        if len(trees) < 3:
            continue
        view = SurveyView(survey, gene=rec.gene, chart=rec.chart)
        got = view.show_mst()
        assert math.isfinite(got) and got == view.mst_extension
        # The numba matrix, built pair by pair from the metric's own distances.
        on_sample = survey.metric.with_sample(cloud_sample(trees, survey.metric))
        n = len(trees)
        D = np.zeros((n, n))
        for a in range(n):
            for b in range(a + 1, n):
                D[a, b] = D[b, a] = on_sample.distance(trees[a], trees[b])
        edges = minimum_spanning_tree_of_distances(D)
        anchors = survey.framework.anchors_on_placement_taxa(rec.chart, rec.gene,
                                                             n=rec.quartet_n)
        x, y, _logL, _z = archive.points(coords="cartesian", anchors=anchors)
        assert got == mst_extension(None, np.column_stack([x, y]), edges=edges)
        ij = np.array(keys, dtype=np.int64).reshape(-1, 2)
        links = np.frombuffer(view.chart.links, dtype="<i4").reshape(-1, 2, 2)
        assert links.tolist() == np.stack([ij[edges[:, 0]], ij[edges[:, 1]]],
                                          axis=1).tolist()
        checked += 1
    assert checked, "no record of the survey holds three elites"


@needs_markers
def test_the_record_fidelity_of_a_quartet_record_needs_the_framework(
        quartet_survey_file):
    from hifuku.fidelity import measure_record
    from hifuku.survey_io import Survey
    survey = Survey.load(quartet_survey_file)
    _run, rec = next(iter(survey.records()))
    with pytest.raises(ValueError, match="framework"):
        measure_record(rec, survey.metric)


@needs_markers
def test_a_stored_sample_that_differs_is_refused_on_load(quartet_survey_file,
                                                         tmp_path):
    import shutil

    import h5py

    from hifuku.seal import ProvenanceError
    from hifuku.survey_io import Survey
    changed = tmp_path / "changed.h5"
    shutil.copy(quartet_survey_file, changed)
    with h5py.File(changed, "r+") as f:
        run = f["runs"][sorted(f["runs"])[0]]
        record = run["surveys"][sorted(run["surveys"])[0]]
        stored = int(record.attrs["quartet_n"])
        record.attrs["quartet_n"] = stored + 1
    with pytest.raises(ProvenanceError,
                       match=f"states a quartet sample of N = {stored + 1} "
                             f"quartets.*give N = {stored}"):
        Survey.load(changed)


@needs_markers
def test_the_sample_check_names_the_mismatch(quartet_survey_file):
    """The check is apart from the seal: it computes N_g again."""
    from hifuku.survey_io import Survey, _quartet_sample_problems
    survey = Survey.load(quartet_survey_file)
    rec = next(rec for _run, rec in survey.records())
    assert _quartet_sample_problems(rec, survey.framework, {}) == []
    rec.quartet_n = 7
    problems = _quartet_sample_problems(rec, survey.framework, {})
    assert len(problems) == 1 and "N = 7 quartets" in problems[0]
    assert f"cap {survey.framework.quartet_n}" in problems[0]
    rec.quartet_n = 0
    problems = _quartet_sample_problems(rec, survey.framework, {})
    assert len(problems) == 1
    assert "does not state its quartet sample" in problems[0]


def test_the_task_digest_covers_the_cap_and_the_cell():
    from hifuku.digest import task_digest
    from hifuku.params import DIGESTED_FIELDS

    def digest(n, cell):
        return task_digest(
            framework_digest="f" * 64, anchors=[("a", "1"), ("b", "2"),
                                                ("c", "3")],
            gene=("g", "4"), model="lg", metric_w=0.0, metric="quartet",
            quartet=(n, 1, 1.0, 10.0, 0.0),
            params=ArchiveParams(cell=cell, n_iters=10),
            digested=DIGESTED_FIELDS)

    assert digest(QUARTET_N, 0.02) != digest(QUARTET_N // 2, 0.02)
    assert digest(QUARTET_N, 0.02) != digest(QUARTET_N, 0.03)


def test_the_seal_covers_the_sample_of_a_quartet_record():
    from types import SimpleNamespace

    from hifuku.seal import record_facts
    archive = SimpleNamespace(cell=0.02, origin=0.0, capacity=0, n_dropped=0)
    base = dict(gene="g", chart=0, model="lg", device="cpu", n_iters=1,
                seed=0, n_walkers=1, checkpoint_every=1, halted=False,
                halt_iter=-1, archive=archive, precision={}, wall_seconds=0.0,
                cpu_seconds=0.0, device_seconds=0.0, checkpoint_seconds=None)
    branch = record_facts(SimpleNamespace(**base, quartet_n=0))
    quartet = record_facts(SimpleNamespace(**base, quartet_n=2184))
    assert "quartet_n" not in branch
    assert quartet["quartet_n"] == 2184


@needs_markers
def test_ordination_of_a_quartet_survey_takes_k_from_its_framework(quartet_survey_file):
    from hifuku.ordination import distances
    from hifuku.survey_io import Survey
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        survey = Survey.load(quartet_survey_file)
        D = distances(survey)
    n = len(survey.points())
    assert D.shape == (n, n)
    assert np.all(np.isfinite(D)) and np.array_equal(D, D.T)
