"""Tests for the chart fidelity of an archive, and its storage in a survey file.

Two identities carry the measurement, both verified in
``docs/theory/algebra/venna2001neighborhood-gower1966pcoa-chart-fidelity.py``.
The squared distance over all pairs is the spread about the centroid, so the
fraction kept needs no distance matrix.  Trustworthiness and continuity are
means of per-point penalties, so computing them row by row gives the values of
:func:`hifuku.ordination.faithfulness`, and a sample of rows estimates them
without bias, with a standard error that the tests check against the spread of
many samples.

Ref: venna2001neighborhood, gower1966pcoa.
"""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest
from scipy.spatial.distance import pdist, squareform

from hifuku.fidelity import ChartFidelity, chart_fidelity
from hifuku.ordination import faithfulness
from hifuku.survey_io import Survey

from tests.conftest import make_record, make_run
from tests.fixture_inputs import SYNTHETIC_2D as _SYNTH


def _cloud(n, dim=12, seed=0):
    """Points in ``dim`` dimensions, a noisy plane of them, and residuals.

    The plane is the first two coordinates with noise added, so it keeps some
    neighborhoods and loses others, as a chart does.
    """
    rng = np.random.default_rng(seed)
    V = rng.normal(size=(n, dim)) * np.linspace(2.0, 0.2, dim)
    X = V[:, :2] + rng.normal(scale=0.5, size=(n, 2))
    z = np.linalg.norm(V[:, 2:], axis=1)
    return V, X, z


# ---- the measures ----------------------------------------------------------

def test_the_fraction_kept_is_the_ratio_over_all_pairs():
    V, X, z = _cloud(300)
    f = chart_fidelity(V, X, z)
    want = (pdist(X) ** 2).sum() / (pdist(V) ** 2).sum()
    assert f.squared_distance_kept == pytest.approx(want, rel=1e-12)


@pytest.mark.parametrize("n", [50, 301])
def test_the_exact_measures_match_faithfulness(n):
    """Row blocks give the values of the full-matrix computation."""
    V, X, z = _cloud(n, seed=n)
    f = chart_fidelity(V, X, z, k=10)
    want = faithfulness(squareform(pdist(V)), X, k=10)
    assert f.exact and f.rows == n
    assert f.trustworthiness == pytest.approx(want.trustworthiness, abs=1e-12)
    assert f.continuity == pytest.approx(want.continuity, abs=1e-12)
    assert f.trustworthiness_se == 0.0 and f.continuity_se == 0.0


def test_the_residual_summary_is_the_median_and_the_90th_percentile():
    V, X, z = _cloud(200)
    f = chart_fidelity(V, X, z)
    assert f.z_median == np.median(z)
    assert f.z_p90 == np.quantile(z, 0.9)


def test_a_sample_estimates_the_measures_without_bias():
    """The mean of many sampled estimates approaches the exact value.

    The bound is four standard errors of the mean of the draws, from the
    standard error each draw reports, so the test does not depend on one
    tolerance chosen by hand.
    """
    V, X, z = _cloud(600, seed=3)
    exact = chart_fidelity(V, X, z)
    draws = [chart_fidelity(V, X, z, exact_max=0, sample=120, seed=s)
             for s in range(60)]
    for name in ("trustworthiness", "continuity"):
        values = np.array([getattr(d, name) for d in draws])
        se = np.mean([getattr(d, f"{name}_se") for d in draws])
        assert abs(values.mean() - getattr(exact, name)) < 4 * se / np.sqrt(60)
        # The reported standard error describes the spread of the draws.
        assert 0.5 < values.std(ddof=1) / se < 2.0


def test_a_sample_states_its_size():
    V, X, z = _cloud(500)
    f = chart_fidelity(V, X, z, exact_max=100, sample=80, seed=1)
    assert not f.exact and f.rows == 80 and f.n == 500
    assert f.trustworthiness_se > 0.0


def _same(a, b):
    """Two measurements agree in every field, NaN agreeing with NaN."""
    from dataclasses import astuple
    return all(x == y or (isinstance(x, float) and np.isnan(x) and np.isnan(y))
               for x, y in zip(astuple(a), astuple(b)))


def test_a_sample_as_large_as_the_archive_is_exact():
    V, X, z = _cloud(120)
    assert _same(chart_fidelity(V, X, z, exact_max=0, sample=500),
                 chart_fidelity(V, X, z))


def test_one_seed_gives_one_sample():
    V, X, z = _cloud(500)
    a = chart_fidelity(V, X, z, exact_max=0, sample=60, seed=7)
    b = chart_fidelity(V, X, z, exact_max=0, sample=60, seed=7)
    assert _same(a, b)


def _pair_function(V):
    """Tree distances of listed pairs from the coordinates ``V``."""
    def pair_distances(pairs):
        return np.linalg.norm(V[pairs[:, 0]] - V[pairs[:, 1]], axis=1)
    return pair_distances


def _close(a, b, rel=1e-9):
    """Two measurements agree in every field, to rounding."""
    from dataclasses import astuple
    for x, y in zip(astuple(a), astuple(b)):
        if isinstance(x, float):
            assert (np.isnan(x) and np.isnan(y)) or x == pytest.approx(y, rel=rel, abs=1e-12)
        else:
            assert x == y


@pytest.mark.parametrize("exact_max", [10_000, 100])
def test_the_distance_measures_are_the_coordinate_measures(exact_max):
    """From the distances of pairs, every measure has the value that the
    coordinates give, exact and from a sample of rows.  The fraction kept
    from a sample of rows is an estimate, so it agrees only when every row
    is read."""
    from hifuku.fidelity import distance_fidelity
    V, X, z = _cloud(400, seed=5)
    places = X / 10.0
    kwargs = dict(places=places, cell=0.05, exact_max=exact_max, sample=150, seed=4)
    want = chart_fidelity(V, X, z, **kwargs)
    got = distance_fidelity(_pair_function(V), X, z, **kwargs)
    if exact_max < 400:
        assert got.rows == 150
        assert got.squared_distance_kept == pytest.approx(
            want.squared_distance_kept, rel=0.2)
        got = type(got)(**{**got.__dict__,
                           "squared_distance_kept": want.squared_distance_kept})
    _close(got, want)


def test_the_sampled_spread_of_distances_has_no_bias():
    """The mean of the sampled estimates of the fraction kept approaches the
    exact value.  The bound is four standard errors of the mean of the
    draws, from their own spread."""
    from hifuku.fidelity import distance_fidelity
    V, X, z = _cloud(300, seed=8)
    exact = chart_fidelity(V, X, z).squared_distance_kept
    # The estimate is a ratio with the spread of the trees as denominator, so
    # the test compares the inverse, which is linear in the estimate.
    draws = np.array([1.0 / distance_fidelity(_pair_function(V), X, z, exact_max=0,
                                              sample=40, seed=s).squared_distance_kept
                      for s in range(80)])
    se = draws.std(ddof=1) / np.sqrt(draws.size)
    assert abs(draws.mean() - 1.0 / exact) < 4 * se


def test_too_few_elites_for_the_neighborhood_leave_the_measures_undefined():
    """k must be below n / 2; the fraction kept is still defined."""
    V, X, z = _cloud(15)
    f = chart_fidelity(V, X, z, k=10)
    assert np.isnan(f.trustworthiness) and np.isnan(f.continuity)
    assert np.isfinite(f.squared_distance_kept)


def test_the_within_cell_distances_are_those_of_every_pair_within_one_cell():
    """Brute force over all pairs: the pairs whose places are at most one cell
    side apart, and the median over all pairs."""
    V, X, z = _cloud(300, seed=6)
    places = X / 40.0
    cell = 0.01
    f = chart_fidelity(V, X, z, places=places, cell=cell)
    D, B = squareform(pdist(V)), squareform(pdist(places))
    iu = np.triu_indices(300, 1)
    near = D[iu][B[iu] <= cell]
    assert near.size > 20
    assert f.cell_pairs == near.size
    assert f.cell_median == pytest.approx(np.median(near), rel=1e-9)
    assert f.cell_p90 == pytest.approx(np.quantile(near, 0.9), rel=1e-9)
    assert f.distance_median == pytest.approx(np.median(D[iu]), rel=1e-9)
    assert f.cell_ratio == pytest.approx(np.median(near) / np.median(D[iu]), rel=1e-9)


def test_a_sample_estimates_the_median_from_its_rows_to_every_other_elite():
    V, X, z = _cloud(500, seed=7)
    f = chart_fidelity(V, X, z, exact_max=100, sample=60, seed=3)
    rows = np.sort(np.random.default_rng(3).choice(500, size=60, replace=False))
    D = squareform(pdist(V))
    others = D[rows][np.arange(500)[None, :] != rows[:, None]]
    assert f.rows == 60
    assert f.distance_median == pytest.approx(np.median(others), rel=1e-9)
    # An estimate of the median over all pairs, near it.
    assert f.distance_median == pytest.approx(np.median(pdist(V)), rel=0.05)


def test_without_places_the_within_cell_measure_is_undefined():
    V, X, z = _cloud(100, seed=8)
    f = chart_fidelity(V, X, z)
    assert f.cell_pairs == 0 and np.isnan(f.cell_median) and np.isnan(f.cell_ratio)
    assert f.distance_median > 0
    # Places so far apart that no pair lies within one cell.
    far = chart_fidelity(V, X, z, places=np.arange(200.0).reshape(100, 2) * 10, cell=0.5)
    assert far.cell_pairs == 0 and np.isnan(far.cell_ratio)


def test_the_spanning_tree_is_as_short_as_scipy_finds():
    from scipy.sparse.csgraph import minimum_spanning_tree as scipy_mst

    from hifuku.fidelity import minimum_spanning_tree
    V, _X, _z = _cloud(250)
    edges = minimum_spanning_tree(V)
    D = squareform(pdist(V))
    assert edges.shape == (249, 2)
    assert len({int(v) for e in edges for v in e}) == 250
    assert D[edges[:, 0], edges[:, 1]].sum() == pytest.approx(scipy_mst(D).sum(), rel=1e-12)


def test_the_tree_of_distances_is_the_tree_of_the_points_edge_for_edge():
    from hifuku.fidelity import minimum_spanning_tree, minimum_spanning_tree_of_distances
    V, _X, _z = _cloud(120, seed=2)
    D = squareform(pdist(V))
    assert np.array_equal(minimum_spanning_tree_of_distances(D), minimum_spanning_tree(V))
    # Squared distances order the points the same way.
    assert np.array_equal(minimum_spanning_tree_of_distances(D ** 2),
                          minimum_spanning_tree(V))
    # Points on an integer grid have many exact ties; the lower index joins first.
    g = np.array([(a, b) for a in range(5) for b in range(5)], dtype=np.float64)
    assert np.array_equal(minimum_spanning_tree_of_distances(squareform(pdist(g))),
                          minimum_spanning_tree(g))


def test_the_tree_of_distances_of_few_points_has_the_shapes_of_the_tree():
    from hifuku.fidelity import minimum_spanning_tree_of_distances
    for n, rows in [(0, 0), (1, 0), (2, 1)]:
        edges = minimum_spanning_tree_of_distances(np.zeros((n, n)))
        assert edges.shape == (rows, 2) and edges.dtype == np.int64
    assert minimum_spanning_tree_of_distances(np.array([[0.0, 3.0], [3.0, 0.0]])).tolist() \
        == [[0, 1]]


def test_the_tree_of_distances_refuses_a_nan_and_a_disconnected_point():
    from hifuku.fidelity import minimum_spanning_tree_of_distances
    nan = np.array([[0.0, 1.0, 2.0], [1.0, 0.0, np.nan], [2.0, np.nan, 0.0]])
    with pytest.raises(ValueError, match="NaN"):
        minimum_spanning_tree_of_distances(nan)
    far = np.array([[0.0, 1.0, np.inf], [1.0, 0.0, np.inf], [np.inf, np.inf, 0.0]])
    with pytest.raises(ValueError, match="finite"):
        minimum_spanning_tree_of_distances(far)


def test_the_extension_factor_of_a_given_tree_does_not_read_the_original_points():
    from hifuku.fidelity import minimum_spanning_tree, mst_extension
    V, X, _z = _cloud(80, seed=6)
    edges = minimum_spanning_tree(V)
    assert mst_extension(None, X, edges=edges) == mst_extension(V, X)
    assert np.isnan(mst_extension(None, X[:1], edges=edges[:0]))
    assert np.isnan(mst_extension(V[:0], X[:0]))


def test_the_extension_factor_matches_its_definition():
    """The map length of the tree of the original distances, over the map's
    own minimum, computed here from scipy's tree."""
    from scipy.sparse.csgraph import minimum_spanning_tree as scipy_mst

    from hifuku.fidelity import mst_extension
    V, X, _z = _cloud(250, seed=4)
    T = scipy_mst(squareform(pdist(V))).tocoo()
    M = squareform(pdist(X))
    want = M[T.row, T.col].sum() / scipy_mst(M).sum()
    assert mst_extension(V, X) == pytest.approx(want, rel=1e-12)
    # A map that keeps every distance has a factor of 1.
    assert mst_extension(X, X) == pytest.approx(1.0, rel=1e-12)


def test_mismatched_inputs_are_refused():
    V, X, z = _cloud(40)
    with pytest.raises(ValueError, match="must agree"):
        chart_fidelity(V, X[:-1], z)


# ---- storage ---------------------------------------------------------------

def _measured(rec, **change):
    values = dict(n=400, k=10, rows=400, trustworthiness=0.9, continuity=0.95,
                  trustworthiness_se=0.0, continuity_se=0.0,
                  squared_distance_kept=0.2, z_median=0.3, z_p90=0.4,
                  cell_pairs=120, cell_median=0.15, cell_p90=0.25,
                  distance_median=0.31, result_digest=rec.result_digest)
    return ChartFidelity(**{**values, **change})


@pytest.fixture
def one_run(framework):
    return make_run(framework, "first",
                    [make_record(framework, "gA", task="a" * 64),
                     make_record(framework, "gB", task="b" * 64)])


def test_a_measurement_survives_a_round_trip(tmp_path, framework, one_run):
    survey = Survey(framework=framework, runs=[one_run])
    rec = one_run.surveys[0]
    survey.fidelity[(one_run.run_id, rec.chart, rec.gene)] = _measured(rec)
    out = tmp_path / "s.h5"
    survey.save(out)
    back = Survey.load(out)
    run = back.runs[0]
    assert back.fidelity_of(run, run.record(rec.gene, rec.chart)) == \
        _measured(rec)
    assert back.fidelity_of(run, run.record("gB", rec.chart)) is None


def test_a_measurement_without_the_within_cell_fields_reads_them_as_undefined(
        tmp_path, framework, one_run):
    """A group written before the within-cell measure existed still loads."""
    survey = Survey(framework=framework, runs=[one_run])
    rec = one_run.surveys[0]
    survey.fidelity[(one_run.run_id, rec.chart, rec.gene)] = _measured(rec)
    out = tmp_path / "s.h5"
    survey.save(out)
    with h5py.File(out, "r+") as f:
        for run_group in f["chart_fidelity"].values():
            for g in run_group.values():
                for name in ("cell_pairs", "cell_median", "cell_p90", "distance_median"):
                    del g.attrs[name]
    back = Survey.load(out)
    run = back.runs[0]
    got = back.fidelity_of(run, run.record(rec.gene, rec.chart))
    assert got.trustworthiness == 0.9 and got.cell_pairs == 0
    assert np.isnan(got.cell_median) and np.isnan(got.cell_ratio)


def test_a_label_set_at_save_does_not_lose_the_measurement(tmp_path, framework):
    """The run's group name holds the label, which save can still set."""
    run = make_run(framework, "", [make_record(framework, "gA")])
    survey = Survey(framework=framework, runs=[run])
    rec = run.surveys[0]
    survey.fidelity[(run.run_id, rec.chart, rec.gene)] = _measured(rec)
    out = tmp_path / "named.h5"
    survey.save(out)
    back = Survey.load(out)
    assert back.fidelity_of(back.runs[0], back.runs[0].surveys[0]) is not None


def test_a_measurement_of_other_elites_is_not_returned(framework, one_run):
    survey = Survey(framework=framework, runs=[one_run])
    rec = one_run.surveys[0]
    survey.fidelity[(one_run.run_id, rec.chart, rec.gene)] = _measured(
        rec, result_digest="0" * 64)
    assert survey.fidelity_of(one_run, rec) is None


def test_a_file_without_measurements_loads(tmp_path, framework, one_run):
    out = tmp_path / "bare.h5"
    Survey(framework=framework, runs=[one_run]).save(out)
    with h5py.File(out, "r+") as f:
        del f["chart_fidelity"]
    assert Survey.load(out).fidelity == {}


def test_an_appended_run_writes_its_measurements(tmp_path, framework, one_run):
    out = tmp_path / "grow.h5"
    survey = Survey(framework=framework, runs=[one_run])
    survey.save(out)
    second = make_run(framework, "second",
                      [make_record(framework, "gC", task="c" * 64)],
                      when="2026-02-02T00:00:00+00:00")
    rec = second.surveys[0]
    survey.fidelity[(second.run_id, rec.chart, rec.gene)] = _measured(rec)
    survey.append_run(out, second)
    back = Survey.load(out)
    run = next(r for r in back.runs if r.run_id == second.run_id)
    assert back.fidelity_of(run, run.surveys[0]) == _measured(rec)


def test_a_merge_keeps_the_measurements(tmp_path, framework, one_run):
    from hifuku.merge import merge
    a, b = tmp_path / "a.h5", tmp_path / "b.h5"
    first = Survey(framework=framework, runs=[one_run])
    rec = one_run.surveys[0]
    first.fidelity[(one_run.run_id, rec.chart, rec.gene)] = _measured(rec)
    first.save(a)
    other = make_run(framework, "second",
                     [make_record(framework, "gC", task="c" * 64)],
                     when="2026-02-02T00:00:00+00:00")
    Survey(framework=framework, runs=[other]).save(b)
    merge([a, b], tmp_path / "m.h5")
    back = Survey.load(tmp_path / "m.h5")
    run = next(r for r in back.runs if r.run_id == one_run.run_id)
    assert back.fidelity_of(run, run.record(rec.gene, rec.chart)) == \
        _measured(rec)


# ---- a survey and the command line -----------------------------------------

_present = pytest.mark.skipif(not (_SYNTH / "geneA.fasta").exists(),
                              reason="synthetic dataset absent")


def _survey_args(out, *extra):
    return ["survey", str(_SYNTH / "geneA.fasta"), str(_SYNTH / "geneB.fasta"),
            str(_SYNTH / "geneC.fasta"), str(out), "--device", "cpu",
            "--model", "jc69", "--seed", "0", "--n-iters", "3000",
            "--no-halt", *extra]


@_present
def test_the_survey_command_measures_and_stores_fidelity(tmp_path, capsys):
    from hifuku.cli import main
    from hifuku.fidelity import measure_record
    out = tmp_path / "s.h5"
    main(_survey_args(out))
    assert "chart fidelity" in capsys.readouterr().out
    survey = Survey.load(out)
    for run, rec in survey.records():
        held = survey.fidelity_of(run, rec)
        assert held == measure_record(rec, survey.metric)
    main(["inspect", str(out)])
    assert "fidelity: T=" in capsys.readouterr().out


def test_the_quartet_distance_count_has_no_step_at_the_exact_limit():
    """The exact and the sampled counts are equal at one above
    QUARTET_FIDELITY_EXACT_MAX, so a record just above the limit costs no
    less than one just below, and the count rises by at most the limit."""
    from hifuku.constants import FIDELITY_SAMPLE, QUARTET_FIDELITY_EXACT_MAX
    from hifuku.fidelity import distance_pairs
    counts = np.array([distance_pairs(n) for n in range(1, 3 * QUARTET_FIDELITY_EXACT_MAX)])
    assert np.all(np.diff(counts) >= 0)
    limit = QUARTET_FIDELITY_EXACT_MAX
    step = distance_pairs(limit + 1) - distance_pairs(limit)
    assert 0 <= step <= limit
    assert distance_pairs(limit + 1) == FIDELITY_SAMPLE * (limit + 1)


_PINNED_SURVEY = (Path(__file__).parents[1] / "studies" / "move-mix" / "results_survey"
                  / "20261217T065140Z" / "geneB__m0-s0.h5")


def _record_digest(survey, **kwargs):
    """The SHA-256 of every field of the record measure of each record.

    Each float is written to 12 significant digits.  The measure sums and
    sorts in float64, and a different BLAS or CPU can change the last bits
    of a sum, so the full repr is not stable across machines.  Twelve digits
    keep every change of the computation that a reader can see.
    """
    import dataclasses
    import hashlib
    import math

    from hifuku.fidelity import measure_record

    def field(v):
        if isinstance(v, float):
            return "nan" if math.isnan(v) else f"{v:.12g}"
        return repr(v)

    digest = hashlib.sha256()
    for _run, rec in survey.records():
        f = measure_record(rec, survey.metric, **kwargs)
        digest.update(("|".join(field(getattr(f, x.name))
                                for x in dataclasses.fields(f)) + "\n").encode())
    return digest.hexdigest()


@pytest.mark.skipif(not _PINNED_SURVEY.is_file(), reason="the shipped survey file is absent")
@pytest.mark.parametrize("kwargs, expected", [
    ({}, "5e387ec6b19e99904dd69058b672a64e091c6284d73ceef2d5b532a04954e5c6"),
    (dict(exact_max=30, sample=12),
     "606b97eecc55028e43dfdd114e91f1d130cce37121523e2aeb2ae84851ae8523"),
])
def test_the_branch_score_record_measure_is_pinned(kwargs, expected):
    """The record measure of a branch-score survey does not change.

    The digest covers every field of every record of a shipped survey file,
    on the exact path and on the sampled path.  A change to the measure of
    the branch score changes the digest, so the change must be deliberate.
    """
    survey = Survey.load(_PINNED_SURVEY, verify=False)
    assert _record_digest(survey, **kwargs) == expected


@_present
def test_no_fidelity_skips_the_measurement(tmp_path, capsys):
    from hifuku.cli import main
    out = tmp_path / "s.h5"
    main(_survey_args(out, "--no-fidelity"))
    assert "chart fidelity" not in capsys.readouterr().out
    assert Survey.load(out).fidelity == {}
