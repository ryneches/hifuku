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

import h5py
import numpy as np
import pytest
from scipy.spatial.distance import pdist, squareform

from hifuku.fidelity import ChartFidelity, chart_fidelity
from hifuku.ordination import faithfulness
from hifuku.survey_io import Survey

from tests.conftest import make_record, make_run
from tests.fixture_inputs import STORED_BRANCH_SCORE_SURVEY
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


def _survey_args(out, n_iters, *extra):
    return ["survey", str(_SYNTH / "geneA.fasta"), str(_SYNTH / "geneB.fasta"),
            str(_SYNTH / "geneC.fasta"), str(out), "--device", "cpu",
            "--model", "jc69", "--metric", "branch_score", "--seed", "0",
            "--n-iters", str(n_iters),
            "--no-halt", *extra]


@_present
def test_the_survey_command_measures_and_stores_fidelity(tmp_path, capsys):
    import dataclasses
    import math

    from hifuku.cli import main
    from hifuku.fidelity import measure_record
    out = tmp_path / "s.h5"
    main(_survey_args(out, 1000))
    assert "chart fidelity" in capsys.readouterr().out
    survey = Survey.load(out)
    trustworthiness = []
    for run, rec in survey.records():
        held = dataclasses.astuple(survey.fidelity_of(run, rec))
        measured = dataclasses.astuple(measure_record(rec, survey.metric))
        # A record with too few elites for the neighborhood holds NaN measures.
        assert all(a == b or (a != a and b != b) for a, b in zip(held, measured))
        trustworthiness.append(survey.fidelity_of(run, rec).trustworthiness)
    # The measure ran on enough elites for the neighborhood in one record at least.
    assert any(math.isfinite(t) for t in trustworthiness)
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


_PINNED_SURVEY = STORED_BRANCH_SCORE_SURVEY


def _record_digest(survey, **kwargs):
    """The SHA-256 of every field of the record measure of each record.

    Each float is written to 12 significant digits.  The digest is not
    stable across machines: the trustworthiness depends on the order of
    tied tree distances, which the last bits of a BLAS sum decide (see
    test_the_record_measure_keeps_its_values_that_ties_do_not_change).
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


@pytest.mark.platform_pins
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

    The digests are those of numpy 2.5 on Linux and on macOS.  With numpy
    2.4.6 the trustworthiness of three records changes by 1e-4 to 2e-4,
    because one pair of tied tree distances sorts in the other order.
    """
    survey = Survey.load(_PINNED_SURVEY, verify=False)
    assert _record_digest(survey, **kwargs) == expected


#: For each record of _PINNED_SURVEY, in file order: n, k, squared_distance_kept,
#: z_median, z_p90, cell_pairs, cell_median and cell_p90 of the record measure.
#: The exact path and the sampled path give these same values.
_PINNED_MEASURES = [
    (34, 10, 0.2918327025602501, 0.23266542090188075, 0.3810207586593915, 40,
     0.062470746122223676, 0.3259054855598719),
    (42, 10, 0.21699173293944107, 0.28805990087280214, 0.4417718158630057, 45,
     0.06319062703349516, 0.33041975844215266),
    (42, 10, 0.21680233352732345, 0.2880077561302211, 0.4410556132645123, 45,
     0.06319062703349516, 0.3303431094411214),
    (42, 10, 0.21672873657595784, 0.28810018008265814, 0.44097889964767173, 45,
     0.06257332159370617, 0.3297503881149026),
    (42, 10, 0.214944002177865, 0.2880672048400912, 0.4409630652994788, 47,
     0.06694709421274296, 0.424324030762419),
    (42, 10, 0.22141810469375203, 0.2880386385418464, 0.42572699034839334, 47,
     0.06510098364150584, 0.42056084223215773),
    (42, 10, 0.22069493400030424, 0.28798069666553805, 0.4257191260596514, 47,
     0.0650949933918575, 0.42056084350272344),
    (42, 10, 0.22049541234941739, 0.28795228621405883, 0.42564058586891285, 48,
     0.06506260922448653, 0.451370763533617),
]

#: The distance_median of each record of _PINNED_SURVEY, on the exact path.
_PINNED_EXACT_MEDIANS = [
    0.3913254894239372, 0.43544018003644686, 0.4327991417852273, 0.43240197219892373,
    0.43534195792043145, 0.43116516475080996, 0.43511643648895426, 0.43534474698902675]

#: The distance_median of each record of _PINNED_SURVEY, on the sampled path
#: (12 sampled elites).
_PINNED_SAMPLED_MEDIANS = [
    0.3728252250668154, 0.4507342996635533, 0.4712389417419699, 0.40590218847347626,
    0.41515106434614035, 0.4113048246549757, 0.436154507839691, 0.4015646600077998]


#: For each record of _PINNED_SURVEY, the sums P of the integer penalties of
#: the trustworthiness and of the continuity, so that each measure is
#: 1 - c n P / m (venna2001neighborhood, equations 1 and 2).
_PINNED_EXACT_PENALTIES = [
    (1425, 785), (2762, 1573), (2769, 1570), (2813, 1559), (2910, 1567), (2885, 1540),
    (2897, 1541), (2889, 1539)]

#: As _PINNED_EXACT_PENALTIES, on the sampled path (12 sampled elites).
_PINNED_SAMPLED_PENALTIES = [
    (458, 276), (908, 497), (866, 367), (709, 359), (724, 365), (596, 268), (723, 386),
    (793, 432)]


def _distances(P):
    """The direct distances between the rows of ``P``."""
    diff = P[:, None, :] - P[None, :, :]
    return np.sqrt(np.einsum("ijk,ijk->ij", diff, diff))


def _spread_of(P):
    """The spread of the rows of ``P``, as hifuku.fidelity computes it."""
    centered = P - P.mean(axis=0)
    return float(np.einsum("ij,ij->", centered, centered))


def _chains(row, error, squared_error):
    """The positions of ``row`` in ascending order, cut into chains.

    ``row`` holds distances, each within ``error`` of the exact distance.  A
    reading of the squared distances is within ``squared_error`` of the
    exact one, so two readings can order two positions differently only if
    their exact squared distances differ by ``2 squared_error`` at most.
    Each chain joins neighbors in the order that can change places.
    """
    order = np.argsort(row, kind="stable")
    chains = [[int(order[0])]]
    for a, b, j in zip(row[order[:-1]], row[order[1:]], order[1:]):
        if max(b - error, 0.0) ** 2 - (a + error) ** 2 <= 2.0 * squared_error:
            chains[-1].append(int(j))
        else:
            chains.append([int(j)])
    return chains


def _row_allowance(rank_chains, near_chains, k, n):
    """A bound on the change of one penalty when ties change order.

    The penalty sums max(r - k, 0) over the elites that are among the k
    nearest by ``near_chains``, with r the rank by ``rank_chains``.  A rank
    in a chain of g positions moves by g - 1 at most, and max(r - k, 0) is
    1-Lipschitz.  An elite in a chain of the near order that holds rank k
    and rank k + 1 can enter or leave the k nearest, which changes the
    penalty by n - 1 - k at most.
    """
    near, straddle, count = set(), set(), 0
    for chain in near_chains:
        first, count = count + 1, count + len(chain)
        if first <= k:
            near |= set(chain)
            if count > k:
                straddle |= set(chain)
    allowance = (n - 1 - k) * len(straddle)
    for chain in rank_chains:
        allowance += (len(chain) - 1) * len(set(chain) & near)
    return allowance


def _tie_allowances(tree, tree_error, tree_squared_error, chart, chart_error,
                    chart_squared_error, k):
    """Bounds on the change of the penalty sums of the trustworthiness and of
    the continuity, over every row, when ties change order."""
    n = tree.shape[0]
    trust = cont = 0
    for i in range(n):
        others = np.delete(np.arange(n), i)
        by_tree = [[int(others[j]) for j in c]
                   for c in _chains(tree[i, others], tree_error, tree_squared_error)]
        by_chart = [[int(others[j]) for j in c]
                    for c in _chains(chart[i, others], chart_error, chart_squared_error)]
        trust += _row_allowance(by_tree, by_chart, k, n)
        cont += _row_allowance(by_chart, by_tree, k, n)
    return trust, cont


@pytest.mark.skipif(not _PINNED_SURVEY.is_file(), reason="the shipped survey file is absent")
@pytest.mark.parametrize("kwargs, rows, medians, penalties", [
    ({}, None, _PINNED_EXACT_MEDIANS, _PINNED_EXACT_PENALTIES),
    (dict(exact_max=30, sample=12), 12, _PINNED_SAMPLED_MEDIANS, _PINNED_SAMPLED_PENALTIES),
])
def test_the_record_measure_keeps_its_values_that_ties_do_not_change(
        kwargs, rows, medians, penalties):
    """The record measure of a branch-score survey does not change, on any
    platform.

    The test reads the shipped survey file of
    test_the_branch_score_record_measure_is_pinned.  It compares each field
    with its pinned value, within twice the bound of one float64 reading
    from hifuku.precision.  The split coordinates carry the error of
    split_coordinate_error.  The chart positions come from stored places
    through correctly rounded operations in a fixed order, so they are the
    same on every platform.  The z values are stored.

    The trustworthiness and the continuity are 1 - c n P / m, with an
    integer penalty sum P.  The test recovers P within the rounding bound
    of neighborhood_measure_error.  The indicator block of the branch score
    makes some tree distances equal in exact arithmetic.  A BLAS sum then
    decides their order, so P can change when ties change order.  The test
    counts the pairs that can change order from the data and allows the
    change that they can cause.  For a record with no such pair, P must be
    equal.

    Derived in
    docs/theory/algebra/higham2002accuracy-venna2001neighborhood-record-measure-rounding.py.
    Ref: higham2002accuracy; venna2001neighborhood (equations 1 and 2).
    """
    from fractions import Fraction

    from hifuku.constants import FIDELITY_EXACT_MAX, FIDELITY_SAMPLE
    from hifuku.fidelity import measure_record, sampled_rows
    from hifuku.ordination import split_coordinates
    from hifuku.precision import (coordinate_distance_error, gram_squared_distance_error,
                                  neighborhood_measure_error, order_statistic_error,
                                  ratio_error, root_error, split_coordinate_error,
                                  spread_error)
    from tests.tolerances import two_readings

    survey = Survey.load(_PINNED_SURVEY, verify=False)
    records = [rec for _run, rec in survey.records()]
    assert len(records) == len(_PINNED_MEASURES)
    for rec, pinned, median, pinned_sums in zip(records, _PINNED_MEASURES, medians,
                                                penalties):
        m = measure_record(rec, survey.metric, **kwargs)
        n, k, kept, z_median, z_p90, cell_pairs, cell_median, cell_p90 = pinned
        assert (m.n, m.k, m.rows, m.cell_pairs) == (n, k, rows or n, cell_pairs)
        assert m.result_digest == rec.result_digest

        V = split_coordinates([rec.archive.tree_at(key) for key in rec.archive.elites],
                              survey.metric)
        x, y, _logL, z = rec.archive.points(coords="cartesian")
        X = np.column_stack([x, y])
        eps = split_coordinate_error(V.shape[1] // 2)
        tree, chart = _distances(V), _distances(X)
        tree_error, chart_error = coordinate_distance_error(V, eps), coordinate_distance_error(X)
        tree_sq_error = gram_squared_distance_error(V, eps)
        chart_sq_error = gram_squared_distance_error(X)
        largest = float(tree.max()) + tree_error

        spread_x, spread_v = _spread_of(X), _spread_of(V)
        bound = ratio_error(spread_x, spread_error(X, spread_x),
                            spread_v, spread_error(V, spread_v, eps))
        assert abs(m.squared_distance_kept - kept) <= two_readings(bound)
        bound = order_statistic_error(0.0, float(np.abs(z).max()))
        assert abs(m.z_median - z_median) <= two_readings(bound)
        assert abs(m.z_p90 - z_p90) <= two_readings(bound)
        bound = order_statistic_error(tree_error, largest)
        assert abs(m.cell_median - cell_median) <= two_readings(bound)
        assert abs(m.cell_p90 - cell_p90) <= two_readings(bound)
        # The pairs of distance_median, and the lower of its order statistics.
        sampled = sampled_rows(n, kwargs.get("exact_max", FIDELITY_EXACT_MAX),
                               kwargs.get("sample", FIDELITY_SAMPLE), int(rec.seed))
        pairs = (tree[np.triu_indices(n, 1)] if sampled.size == n
                 else tree[sampled][np.arange(n)[None, :] != sampled[:, None]])
        middle = np.sort(pairs)[(pairs.size - 1) // 2] - tree_error
        bound = order_statistic_error(root_error(tree_sq_error, middle, largest), largest)
        assert abs(m.distance_median - median) <= two_readings(bound)

        c = Fraction(2, n * k * (2 * n - 3 * k - 1)) * n / m.rows
        allowances = _tie_allowances(tree, tree_error, tree_sq_error,
                                     chart, chart_error, chart_sq_error, k)
        for measure, pinned_sum, allowance in zip((m.trustworthiness, m.continuity),
                                                  pinned_sums, allowances):
            total = (1 - Fraction(measure)) / c
            rounding = Fraction(neighborhood_measure_error(measure)) / c
            assert rounding < Fraction(1, 2)
            assert abs(total - round(total)) <= rounding, (measure, total)
            assert abs(round(total) - pinned_sum) <= allowance, (round(total), pinned_sum,
                                                                 allowance)


@_present
def test_no_fidelity_skips_the_measurement(tmp_path, capsys):
    from hifuku.cli import main
    out = tmp_path / "s.h5"
    main(_survey_args(out, 300, "--no-fidelity"))
    assert "chart fidelity" not in capsys.readouterr().out
    assert Survey.load(out).fidelity == {}
