"""Tests for the host survey, the cell rule and the command line under the
quartet metric.

The host backend places each walker on the placement sample of the gene.  It
computes the triangle of the gene and the terms of the three anchors on that
sample once, when it prepares the survey.  A walk step then reads the quartet
columns of the walker only.  The position must be the position that
``locate_tree`` gives with the triangle of the gene, bit for bit.

The synthetic-2d genes have eight taxa, which is below the placement floor
``QUARTET_MIN_TAXA`` and gives a quality floor above one for each anchor
pair.  The survey tests on those genes set the floor to four and build the
chart with the plain constructor, without the pair gate.  They test the
survey machinery, not the chart.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

import hifuku.anchor_triangle as anchor_triangle_module
from hifuku.alignment import load_alignment
from hifuku.anchor_triangle import (AnchorTriangle, QuartetCellWarning,
                                    embed_anchor_triangle, gene_triangle,
                                    quartet_position_error,
                                    quartet_position_spread,
                                    quartet_sample_for_cell, resonant_cell)
from hifuku.archive import _set_global_leaf_indices, locate_tree, run_archive
from hifuku.backend import RunContext
from hifuku.constants import ARCHIVE_CELL, QUARTET_N
from hifuku.cpu_backend import CpuBackend
from hifuku.driver import fit_survey
from hifuku.metric import QuartetMetric, QuartetSample
from hifuku.nj import nj_tree
from hifuku.params import ArchiveParams
from hifuku.substitution import jc69
from hifuku.taxa import TaxonTable

from tests.fixture_inputs import NCLDV_MARKERS, SYNTHETIC_2D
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


@needs_synthetic
def test_survey_positions_are_those_of_locate_tree(synthetic_quartet):
    """Each elite sits where locate_tree puts it with the gene's triangle."""
    tt, alns, trees, chart = synthetic_quartet
    result = run_archive(*trees, alns[0], jc69(), [trees[0]], chart, tt,
                         n_iters=400, seed=4, halt=False)
    triangle = gene_triangle(chart, trees[0])
    for key in result.archive.keys:
        elite = result.archive.elites[key]
        lam1, lam2, z = locate_tree(result.archive.tree_at(key), tt, triangle)
        assert (lam1, lam2) == elite.lam
        assert z == elite.z


@needs_synthetic
def test_branch_score_survey_does_not_change(three_gene_anchors):
    """A short branch-score survey gives the elites it gave before this metric.

    The digest was recorded from the code before the quartet backend existed.
    """
    import hashlib
    s = three_gene_anchors
    result = run_archive(s["r1"], s["r2"], s["r3"], s["alns"]["A"], jc69(),
                         [s["r1"]], s["triangle"], s["tt"], n_iters=2000,
                         seed=7, halt=False)
    h = hashlib.sha256()
    for key, logL, z, lam, newick in elite_rows(result.archive):
        h.update(repr((key, logL, z, lam)).encode())
        h.update(newick.encode())
    assert h.hexdigest()[:16] == BRANCH_SCORE_SURVEY_DIGEST


#: The digest of the elites of the survey of
#: test_branch_score_survey_does_not_change, before the quartet backend.
BRANCH_SCORE_SURVEY_DIGEST = "aa060462c91f9517"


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
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", QuartetCellWarning)
        assert resonant_cell(chart, trees[3], table) == ARCHIVE_CELL


def gene_spread(chart, tree):
    return float(np.max(quartet_position_spread(gene_triangle(chart, tree),
                                                tree)))


def test_small_explicit_cell_warns_and_names_the_matching_sample(sampled_chart):
    table, trees, chart = sampled_chart
    ctx = RunContext(anchors=tuple(trees[:3]), alignment=None, model=None,
                     start_trees=[trees[3]], triangle=chart, taxon_table=table)
    cell = 1e-4
    q = math.comb(40, 4)
    spread = gene_spread(chart, trees[3])
    needed = quartet_sample_for_cell(cell, q, spread)
    assert needed > QUARTET_N
    with pytest.warns(QuartetCellWarning, match=f"N = {needed} quartets"):
        fit_survey(CpuBackend(), ctx, ArchiveParams(cell=cell, n_iters=10))
    assert quartet_position_error(needed, q, spread) <= cell
    assert quartet_position_error(needed - 1, q, spread) > cell


def test_a_cell_above_the_position_error_does_not_warn(sampled_chart):
    table, trees, chart = sampled_chart
    q = math.comb(40, 4)
    error = quartet_position_error(QUARTET_N, q, gene_spread(chart, trees[3]))
    ctx = RunContext(anchors=tuple(trees[:3]), alignment=None, model=None,
                     start_trees=[trees[3]], triangle=chart, taxon_table=table)
    with warnings.catch_warnings():
        warnings.simplefilter("error", QuartetCellWarning)
        fit_survey(CpuBackend(), ctx, ArchiveParams(cell=2.0 * error, n_iters=10))


def test_a_complete_sample_has_no_position_error():
    assert quartet_position_error(70, 70, 5.0) == 0.0


def test_position_spread_predicts_the_spread_over_samples(sampled_chart):
    """The first-order spread matches the spread of positions over samples.

    The triangle stays fixed and the sample of the distances changes with the
    salt.  The predicted standard deviation of each coordinate is
    sigma_i sqrt((Q - N) / (N (Q - 1))).
    """
    from hifuku.anchor_triangle import barycentric
    table, trees, chart = sampled_chart
    tree = trees[3]
    gene = gene_triangle(chart, tree)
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


@needs_markers
def test_run_with_the_quartet_metric_writes_a_quartet_survey(tmp_path, capsys):
    from hifuku.cli import main
    from hifuku.survey_io import Survey
    out = tmp_path / "s.h5"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        main(["run", *_ncldv_paths()[:3], str(out), "--model", "lg",
              "--metric", "quartet", "--device", "cpu", "--n-iters", "60",
              "--no-halt"])
    assert "chart fidelity is not measured" in capsys.readouterr().err
    survey = Survey.load(out)
    assert survey.framework.metric == "quartet"
    records = [rec for _run, rec in survey.records()]
    assert records and all(rec.archive.n_filled > 0 for rec in records)
    assert all(rec.archive.cell == ARCHIVE_CELL for rec in records)


@needs_markers
def test_ordination_of_a_quartet_survey_takes_k_from_its_framework(tmp_path):
    from hifuku.cli import main
    from hifuku.ordination import distances
    from hifuku.survey_io import Survey
    out = tmp_path / "s.h5"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        main(["run", *_ncldv_paths()[:3], str(out), "--model", "lg",
              "--metric", "quartet", "--device", "cpu", "--n-iters", "40",
              "--no-halt", "--no-fidelity"])
        survey = Survey.load(out)
        D = distances(survey)
    n = len(survey.points())
    assert D.shape == (n, n)
    assert np.all(np.isfinite(D)) and np.array_equal(D, D.T)
