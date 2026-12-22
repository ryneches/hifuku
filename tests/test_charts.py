"""Tests for the chart candidate table and the selection policy.

Measurement is separated from policy.  ``chart_table`` measures every triple a
pool of anchors admits, once, and ``select`` is one policy over that table.  A
caller may filter Q, read a fit row, or choose by eye instead, and the expensive
measurement is already done.

Ref: deleeuw2009smacof for the weighted re-embedding, verified in
``docs/theory/algebra/deleeuw2009smacof-majorization.py``.
"""
from __future__ import annotations

import itertools
from dataclasses import replace

import numpy as np
import pytest

from hifuku.alignment import load_alignment
from hifuku.archive import _set_global_leaf_indices, _vary
from hifuku.anchor_triangle import anchor_distances
from hifuku.charts import (ChartTable, _pairwise, assign_genes, chart_table,
                           farthest_point_pool, framework_score, pool_table,
                           smacof, smacof_many)
from hifuku.constants import FRAMEWORK_SCORE_QUANTILE
from hifuku.metric import BranchScoreMetric
from hifuku.nj import nj_tree
from hifuku.ordination import mds
from hifuku.params import ArchiveParams
from hifuku.taxa import TaxonTable

from tests.fixture_inputs import SYNTHETIC_2D as _SYNTH  # noqa: E402

pytestmark = pytest.mark.skipif(not (_SYNTH / "geneA.fasta").exists(),
                                reason="synthetic dataset absent")


@pytest.fixture(scope="module")
def pool():
    """Six anchors on one namespace: three genes and three variants."""
    tt = TaxonTable()
    trees, labels = [], []
    for gene in ("A", "B", "C"):
        aln = load_alignment(str(_SYNTH / f"gene{gene}.fasta"), tt)
        trees.append(nj_tree(aln, tt))
        labels.append(gene)
    rng = np.random.default_rng(0)
    while len(trees) < 6:
        child, _kind = _vary(trees[len(trees) % 3], tt, rng, 0.3, 0.5,
                             ArchiveParams().move_thresholds)
        if child is not None:
            _set_global_leaf_indices(child, tt)
            trees.append(child)
            labels.append(f"v{len(trees)}")
    return trees, labels, BranchScoreMetric(w=0.5)


@pytest.fixture(scope="module")
def table(pool):
    trees, labels, metric = pool
    return chart_table(trees, labels, metric)


# ---- measuring the misfit only where it is read ----------------------------

def test_the_misfit_of_chosen_charts_matches_the_whole_table(pool):
    """Measuring a few columns must agree with measuring all of them."""
    trees, labels, metric = pool
    lazy = chart_table(trees, labels, metric)
    eager = chart_table(trees, labels, metric, measure_fit=True)
    rows = np.array([0, 2])
    assert lazy.fit is None
    assert eager.fit is not None
    np.testing.assert_allclose(lazy.misfit(rows), eager.fit[:, rows],
                               equal_nan=True)


def test_building_a_table_measures_no_misfit(pool):
    """The table is the measurement a candidate pool needs, and no more."""
    trees, labels, metric = pool
    assert chart_table(trees, labels, metric).fit is None


def test_the_farthest_point_pool_spans_more_than_a_near_one():
    """The pool exists to span the set, so it must beat a huddle."""
    from scipy.spatial.distance import pdist, squareform
    truth = np.array([[0., 0.], [0.1, 0.], [0.2, 0.], [5., 0.], [0., 5.]])
    D = squareform(pdist(truth))
    picked = farthest_point_pool(D, 3)
    assert set(picked.tolist()) == {0, 3, 4}


def test_the_farthest_point_pool_ignores_an_unmeasurable_pair():
    """A NaN distance carries no information and must not win a maximum."""
    from scipy.spatial.distance import pdist, squareform
    truth = np.array([[0., 0.], [1., 0.], [2., 0.], [3., 0.]])
    D = squareform(pdist(truth))
    D[0, 3] = D[3, 0] = np.nan
    picked = farthest_point_pool(D, 3)
    assert len(set(picked.tolist())) == 3
    assert np.all(picked < 4)


def test_two_identical_trees_leave_the_pool_usable(pool):
    """A zero distance makes a degenerate triangle, not a broken pool."""
    trees, labels, metric = pool
    doubled = list(trees) + [trees[0]]
    names = list(labels) + ["copy"]
    t = chart_table(doubled, names, metric)
    chosen = t.select()
    assert len(chosen) > 0
    assert np.all(np.isfinite(t.Q[chosen]))


def test_the_score_is_the_quantile_of_each_gene_s_best_chart(pool):
    """Each gene counts once, through the chart it sits flattest on."""
    trees, labels, metric = pool
    t = chart_table(trees, labels, metric)
    chosen = t.select()
    per_gene = np.nanmin(t.misfit(chosen), axis=1)
    assert framework_score(t, chosen) == pytest.approx(
        float(np.quantile(per_gene, FRAMEWORK_SCORE_QUANTILE)))


def test_a_gene_on_no_chart_is_not_scored_away(pool):
    """A framework that cannot chart one of its genes is not a candidate."""
    trees, labels, metric = pool
    t = chart_table(trees, labels, metric)
    chosen = t.select()
    broken = replace(t, fit=np.full((len(t.genes), t.triples.shape[0]), np.nan))
    with pytest.raises(ValueError, match="fits none"):
        framework_score(broken, chosen)


def test_a_pool_table_equals_one_measured_from_scratch(pool):
    """Slicing the whole graph must give what measuring the pool alone gives."""
    trees, labels, metric = pool
    D, B = anchor_distances(trees, metric)
    picked = [0, 1, 3, 4]
    sliced = pool_table(picked, trees, labels, D, B, metric,
                        genes=labels, gene_trees=trees)
    direct = chart_table([trees[i] for i in picked],
                         [labels[i] for i in picked], metric,
                         genes=labels, gene_trees=trees)
    np.testing.assert_allclose(sliced.D, direct.D, equal_nan=True)
    np.testing.assert_allclose(sliced.Q, direct.Q, equal_nan=True)
    assert sliced.labels == direct.labels


# ---- the table -------------------------------------------------------------

def test_the_table_measures_every_triple(table):
    n = len(table.labels)
    assert table.triples.shape == (n * (n - 1) * (n - 2) // 6, 3)
    assert table.Q.shape == (table.triples.shape[0],)


def test_the_triples_are_canonical(table):
    """Stored a < b < c, not as a dense tensor six times over."""
    assert np.all(table.triples[:, 0] < table.triples[:, 1])
    assert np.all(table.triples[:, 1] < table.triples[:, 2])


def test_the_graph_is_square_over_the_labels(table):
    n = len(table.labels)
    assert table.D.shape == (n, n)
    assert table.B.shape == (n, n)


def test_the_fit_has_one_row_per_gene(table):
    every = np.arange(table.triples.shape[0])
    assert table.misfit(every).shape == (len(table.genes), every.size)


def test_the_dense_view_agrees_on_every_permutation(table):
    """as_tensor is a convenience for small N; it must not disagree."""
    dense = table.as_tensor()
    n = len(table.labels)
    assert dense.shape == (n, n, n)
    for row, (a, b, c) in enumerate(table.triples):
        for p in itertools.permutations((a, b, c)):
            assert dense[p] == pytest.approx(table.Q[row], nan_ok=True)


def test_the_dense_view_is_undefined_on_a_repeated_index(table):
    dense = table.as_tensor()
    for i in range(len(table.labels)):
        assert np.isnan(dense[i, i, 0])
        assert np.isnan(dense[i, 0, i])


def test_quality_does_not_depend_on_the_order_within_a_triple(table):
    """Q belongs to the triangle, not to which anchor was written first."""
    from hifuku.anchor_triangle import triple_quality
    for row, (a, b, c) in enumerate(table.triples):
        for p in itertools.permutations((a, b, c)):
            got = triple_quality(table.D, *p)
            if np.isnan(table.Q[row]):
                assert np.isnan(got)
            else:
                assert got == pytest.approx(table.Q[row], abs=1e-9)


def test_containing_finds_the_triples_that_use_an_anchor(table):
    for index, label in enumerate(table.labels):
        rows = table.containing(label)
        assert rows.size > 0
        assert np.all(np.any(table.triples[rows] == index, axis=1))


# ---- the weighted re-embedding ---------------------------------------------

def test_smacof_never_increases_stress():
    """The sandwich inequality: each majorization step cannot go uphill."""
    rng = np.random.default_rng(0)
    pts = rng.normal(size=(30, 4))
    from scipy.spatial.distance import pdist, squareform
    D = squareform(pdist(pts))
    W = np.ones_like(D)
    np.fill_diagonal(W, 0.0)
    _X, history = smacof(D, W, dim=2, seed=0, history=True)
    assert len(history) > 1
    assert all(b <= a + 1e-12 for a, b in zip(history, history[1:]))


def test_smacof_recovers_an_exact_two_dimensional_configuration():
    rng = np.random.default_rng(1)
    truth = rng.normal(size=(25, 2))
    from scipy.spatial.distance import pdist, squareform
    D = squareform(pdist(truth))
    W = np.ones_like(D)
    np.fill_diagonal(W, 0.0)
    X = smacof(D, W, dim=2, seed=0)
    assert np.allclose(squareform(pdist(X)), D, atol=1e-6)


def test_smacof_ignores_a_pair_whose_weight_is_zero():
    """A zero weight is the missing-value structure the paper describes."""
    rng = np.random.default_rng(2)
    truth = rng.normal(size=(20, 2))
    from scipy.spatial.distance import pdist, squareform
    D = squareform(pdist(truth))
    W = np.ones_like(D)
    np.fill_diagonal(W, 0.0)
    broken = D.copy()
    broken[0, 1] = broken[1, 0] = 99.0          # a wildly wrong dissimilarity
    W[0, 1] = W[1, 0] = 0.0                     # which the weight excludes
    X = smacof(broken, W, dim=2, seed=0)
    got = squareform(pdist(X))
    kept = ~np.eye(20, dtype=bool)
    kept[0, 1] = kept[1, 0] = False
    assert np.allclose(got[kept], D[kept], atol=1e-5)


# ---- reconstruction error --------------------------------------------------

def test_the_complete_edge_set_is_at_least_as_good_as_classical_scaling(table):
    """SMACOF minimizes stress; classical scaling minimizes a different loss."""
    every = np.arange(table.triples.shape[0])
    score = table.reconstruction_error(every)
    classical = _stress_of(table.D, mds(table.D, dim=2))
    assert score <= classical + 1e-9


def _stress_of(D, X):
    from scipy.spatial.distance import pdist, squareform
    d = squareform(pdist(X))
    upper = np.triu_indices_from(D, k=1)
    return float(np.sqrt(((D[upper] - d[upper]) ** 2).sum()
                         / (D[upper] ** 2).sum()))


def test_the_error_is_scored_over_every_pair_not_only_the_kept_ones(table):
    """A thin set must not score well merely for having fewer edges."""
    one = table.reconstruction_error(np.array([0]))
    every = table.reconstruction_error(np.arange(table.triples.shape[0]))
    assert every < one


def test_the_error_is_non_negative(table):
    assert table.reconstruction_error(np.array([0, 1])) >= 0.0


# ---- selection -------------------------------------------------------------

def test_selection_covers_every_anchor(table):
    """Every label must appear, so every anchor can host a chart."""
    chosen = table.select()
    used = set(table.triples[chosen].ravel().tolist())
    assert used == set(range(len(table.labels)))


def test_selection_returns_canonical_triples(table):
    chosen = table.select()
    assert chosen.ndim == 1
    assert np.all(chosen < table.triples.shape[0])
    assert len(set(chosen.tolist())) == len(chosen)


def test_a_looser_tolerance_selects_no_more_charts(table):
    """tol is the least error a chart must remove to earn its place."""
    tight = table.select(tol=1e-6)
    loose = table.select(tol=0.5)
    assert len(loose) <= len(tight)


def test_selection_skips_a_triple_with_no_quality(pool):
    """A triple that admits no planar triangle is not a chart."""
    trees, labels, metric = pool
    t = chart_table(trees, labels, metric)
    chosen = t.select()
    assert not np.any(np.isnan(t.Q[chosen]))


# ---- assigning genes to charts ---------------------------------------------

def test_assign_genes_separates_the_anchors_from_the_genes(table):
    """One returns a coordinate system, the other work done inside one.

    The anchors become a framework and the genes become a batch, which is what
    lets a second batch be run later on the same charts.
    """
    anchors, genes = assign_genes(table, table.select())
    assert anchors and len(anchors) == len(genes)
    assert all(len(a) == 3 for a in anchors)
    assert all(isinstance(names, list) for names in genes)


def test_every_gene_is_assigned_exactly_once(table):
    _anchors, genes = assign_genes(table, table.select())
    placed = [g for names in genes for g in names]
    assert sorted(placed) == sorted(table.genes)


def test_a_gene_goes_to_the_chart_it_fits_best(table):
    anchors, genes = assign_genes(table, table.select())
    chosen = table.select()
    by_label = dict(zip(anchors, genes))
    measured = table.misfit(chosen)
    for gene_index, gene in enumerate(table.genes):
        best = chosen[np.nanargmin(measured[gene_index])]
        triple = tuple(table.labels[i] for i in table.triples[best])
        assert gene in by_label[triple]


def test_the_result_names_labels_that_exist(table):
    anchors, genes = assign_genes(table, table.select())
    known = set(table.labels)
    for triple, names in zip(anchors, genes):
        assert set(triple) <= known
        assert set(names) <= set(table.genes)


# ---- the package computes, the caller plots --------------------------------

def test_importing_charts_does_not_import_matplotlib():
    import subprocess
    import sys
    import textwrap
    code = textwrap.dedent(f"""
        import sys
        sys.path[:0] = {sys.path!r}
        import hifuku.charts
        sys.exit(1 if 'matplotlib' in sys.modules else 0)
    """)
    done = subprocess.run([sys.executable, "-c", code], capture_output=True,
                          text=True)
    assert done.returncode == 0, done.stderr


# ---- degenerate triples in a larger pool -----------------------------------

@pytest.fixture(scope="module")
def wide_pool():
    """Seven anchors, which admits triples that embed but cannot be solved."""
    tt = TaxonTable()
    trees, labels = [], []
    for gene in ("A", "B", "C"):
        aln = load_alignment(str(_SYNTH / f"gene{gene}.fasta"), tt)
        trees.append(nj_tree(aln, tt))
        labels.append(gene)
    rng = np.random.default_rng(0)
    while len(trees) < 7:
        child, _kind = _vary(trees[len(trees) % 3], tt, rng, 0.3, 0.5,
                             ArchiveParams().move_thresholds)
        if child is not None:
            _set_global_leaf_indices(child, tt)
            trees.append(child)
            labels.append(f"v{len(trees)}")
    return trees, labels, BranchScoreMetric(w=0.5)


def test_a_nearly_collinear_triple_does_not_raise(wide_pool):
    """A finite Q does not promise the barycentric solve will succeed."""
    trees, labels, metric = wide_pool
    t = chart_table(trees, labels, metric, measure_fit=True)   # must not raise
    assert t.fit.shape == (len(t.genes), t.triples.shape[0])


def test_an_unsolvable_triple_is_marked_rather_than_crashing(wide_pool):
    """A triple that embeds can still leave the solve singular, and says so.

    The three anchors are placed on a line, by giving the far side the exact sum
    of the other two.  The triple embeds, so it has a quality, but the matrix the
    barycentric solve inverts loses rank and there is no position to report.

    The geometry is constructed rather than searched for.  This test used to look
    for such a triple among randomly perturbed trees, which made it depend on a
    floating-point coincidence: a change of 1e-13 in the distances moved every
    triple to the solvable side and the assertion silently lost its subject.
    """
    from hifuku.anchor_triangle import AnchorTriangle, embed_anchor_triangle
    from hifuku.charts import _chart_misfit

    trees, labels, metric = wide_pool
    d12, d13 = 1.0, 2.0
    P1, P2, P3 = embed_anchor_triangle(d12, d13, d12 + d13)
    assert P3[1] == pytest.approx(0.0, abs=1e-12), "the three points are collinear"

    dist = np.array([[0.0, d12, d13],
                     [d12, 0.0, d12 + d13],
                     [d13, d12 + d13, 0.0]])
    triangle = AnchorTriangle(P1=P1, P2=P2, P3=P3,
                              r1=trees[0], r2=trees[1], r3=trees[2],
                              dist=dist, qual=np.ones((3, 3)), metric=metric)

    assert np.isnan(_chart_misfit(trees[3], triangle, metric))


def test_a_solvable_triple_reports_a_number(wide_pool):
    """The companion of the case above: a real triple gives a real residual."""
    trees, labels, metric = wide_pool
    t = chart_table(trees, labels, metric, measure_fit=True)
    finite = t.fit[np.isfinite(t.fit)]
    assert finite.size > 0
    assert (finite >= 0.0).all()


def test_selection_still_covers_every_anchor_in_a_wider_pool(wide_pool):
    trees, labels, metric = wide_pool
    t = chart_table(trees, labels, metric)
    used = set(t.triples[t.select()].ravel().tolist())
    assert used == set(range(len(labels)))


def test_genes_are_assigned_from_a_wider_pool(wide_pool):
    trees, labels, metric = wide_pool
    t = chart_table(trees, labels, metric)
    _anchors, genes = assign_genes(t, t.select())
    placed = [g for names in genes for g in names]
    assert sorted(placed) == sorted(t.genes)


def test_selection_terminates_although_the_score_is_not_monotone(wide_pool):
    """select stops on the size of the improvement, not on it being positive.

    Adding a triangle can raise the reconstruction error: the re-embedding
    minimizes stress over the retained pairs while the score measures every
    pair.  A policy that assumed each step helps could loop or stop early.
    """
    trees, labels, metric = wide_pool
    t = chart_table(trees, labels, metric)
    chosen = t.select(tol=0.01)
    assert 0 < len(chosen) <= t.triples.shape[0]
    assert set(t.triples[chosen].ravel().tolist()) == set(range(len(labels)))


# ---------------------------------------------------------------------------
# The misfit criterion weighs triangle shape as well as flatness


def _triangle_at(P1, P2, P3, r1, r2, r3, metric):
    """An AnchorTriangle with chosen geometry, for testing the criterion."""
    from hifuku.anchor_triangle import AnchorTriangle

    pts = [np.asarray(P, dtype=float) for P in (P1, P2, P3)]
    dist = np.array([[float(np.hypot(*(b - a))) for b in pts] for a in pts])
    return AnchorTriangle(P1=pts[0], P2=pts[1], P3=pts[2],
                          r1=r1, r2=r2, r3=r3,
                          dist=dist, qual=np.ones((3, 3)), metric=metric)


class TestChartMisfit:
    """A gene anchors a chart, so its residual there is zero whatever the shape.

    The criterion has to see the shape too, or a gene whose only anchoring
    triangles are near-collinear stays on one of them when a well-formed chart
    it does not anchor would serve it better.
    """

    def test_a_gene_on_a_chart_it_anchors_has_no_residual(self, wide_pool):
        """The residual is zero, so the shape term is the whole score."""
        from hifuku.anchor_triangle import barycentric
        from hifuku.charts import _chart_misfit

        trees, _labels, metric = wide_pool
        tri = _triangle_at((0, 0), (1, 0), (0.5, 0.866),
                           trees[0], trees[1], trees[2], metric)
        s = [float(metric(trees[0], r)[0]) for r in (tri.r1, tri.r2, tri.r3)]
        _lam, z = barycentric(s[0], s[1], s[2], tri)
        assert abs(float(z)) == 0.0
        # An equilateral chart is isotropic, so the score is near zero.
        assert _chart_misfit(trees[0], tri, metric) < 0.15

    def test_a_flat_triangle_costs_the_gene_that_anchors_it(self, wide_pool):
        """Same gene, same zero residual, worse shape, higher score."""
        from hifuku.charts import _chart_misfit

        trees, _labels, metric = wide_pool
        round_tri = _triangle_at((0, 0), (1, 0), (0.5, 0.866),
                                 trees[0], trees[1], trees[2], metric)
        flat_tri = _triangle_at((0, 0), (1, 0), (0.5, 0.02),
                                trees[0], trees[1], trees[2], metric)
        assert _chart_misfit(trees[0], flat_tri, metric) > \
            _chart_misfit(trees[0], round_tri, metric)

    def test_a_well_formed_chart_can_beat_a_flat_one_the_gene_anchors(self, wide_pool):
        """The property the criterion exists for.

        The gene anchors the flat chart and sits off the plane of the round one.
        Its residual is zero on the flat chart and positive on the round one, so
        flatness alone would always choose the flat chart.  Shape reverses it.
        """
        from hifuku.charts import _chart_misfit

        trees, _labels, metric = wide_pool
        flat_anchoring = _triangle_at((0, 0), (1, 0), (0.5, 0.001),
                                      trees[0], trees[1], trees[2], metric)
        round_other = _triangle_at((0, 0), (1, 0), (0.5, 0.866),
                                   trees[1], trees[2], trees[3], metric)

        flat_score = _chart_misfit(trees[0], flat_anchoring, metric)
        round_score = _chart_misfit(trees[0], round_other, metric)
        assert flat_score > round_score, (
            f"a near-collinear chart the gene anchors ({flat_score:.4f}) must "
            f"lose to a well-formed chart it does not ({round_score:.4f})")


# ---- anchor pairs the metric cannot measure --------------------------------
#
# The metric gives NaN for two trees that share fewer taxa than
# METRIC_MIN_SHARED_TAXA, so a pool of sparse alignments puts NaN in D.  Such a
# pair carries no distance, which is what a weight of zero already means to
# smacof, so selection reads it as a pair no chart measures.

def _table_with_an_unmeasurable_pair(seed=0, nan_pair=(0, 1)):
    """A five-anchor table whose geometry is exact but for one missing pair."""
    from scipy.spatial.distance import pdist, squareform

    from hifuku.charts import triple_quality

    rng = np.random.default_rng(seed)
    truth = rng.normal(size=(5, 2))
    D = squareform(pdist(truth))
    i, j = nan_pair
    D[i, j] = D[j, i] = np.nan
    labels = [f"g{k}" for k in range(5)]
    triples = np.array(list(itertools.combinations(range(5), 3)), dtype=int)
    Q = np.array([triple_quality(D, a, b, c) for a, b, c in triples])
    B = np.ones_like(D)
    fit = np.zeros((len(labels), triples.shape[0]), dtype=np.float64)
    return ChartTable(labels=labels, D=D, B=B, triples=triples, Q=Q,
                      genes=list(labels), fit=fit), truth


def test_the_error_is_finite_when_a_pair_cannot_be_measured():
    """An unmeasurable pair must not make the whole score NaN.

    A NaN score cannot be compared, so it disables both the tolerance test that
    stops selection and the ``min`` that picks the best chart.
    """
    table, _truth = _table_with_an_unmeasurable_pair()
    score = table.reconstruction_error(np.arange(table.triples.shape[0]))
    assert np.isfinite(score), f"expected a finite error, got {score}"


def test_smacof_measures_each_configuration_once(monkeypatch):
    """The majorization moves to one configuration per step and scores it.

    Measuring the distances is the cost of a step, so measuring the same
    configuration twice doubles the work of the whole search that calls this.
    """
    import hifuku.charts as charts

    rng = np.random.default_rng(0)
    from scipy.spatial.distance import pdist, squareform
    D = squareform(pdist(rng.normal(size=(12, 2))))
    W = np.ones_like(D)
    np.fill_diagonal(W, 0.0)

    calls = []
    real = charts._pairwise
    monkeypatch.setattr(charts, "_pairwise",
                        lambda X: (calls.append(1), real(X))[1])
    _X, trace = charts.smacof(D, W, dim=2, history=True)
    # One per configuration: the start, then one per step taken.
    assert len(calls) == len(trace)


def test_smacof_drops_a_pair_whose_distance_is_not_finite():
    """A missing distance must act as the zero weight it is.

    Reading it instead would spread NaN through the stress, and the entry would
    otherwise survive into the result because stress never moves such a pair.
    """
    from scipy.spatial.distance import pdist, squareform

    rng = np.random.default_rng(0)
    truth = rng.normal(size=(5, 2))
    D = squareform(pdist(truth))

    unmeasured = D.copy()
    unmeasured[0, 1] = unmeasured[1, 0] = np.nan
    weighted = np.ones((5, 5))
    np.fill_diagonal(weighted, 0.0)

    wrong = D.copy()
    wrong[0, 1] = wrong[1, 0] = 99.0            # a wildly wrong dissimilarity
    excluded = weighted.copy()
    excluded[0, 1] = excluded[1, 0] = 0.0       # which a zero weight drops

    nan_fit = smacof(unmeasured, weighted, dim=2)
    zero_weight_fit = smacof(wrong, excluded, dim=2)
    assert np.allclose(_pairwise(nan_fit), _pairwise(zero_weight_fit),
                       atol=1e-9)


def test_selection_scores_every_chart_it_chooses():
    """``min`` over the scores must not be won by a NaN that comes first."""
    table, _truth = _table_with_an_unmeasurable_pair()
    chosen = table.select()
    assert len(chosen) > 0
    assert np.isfinite(table.reconstruction_error(chosen))


# ---- solving many candidate sets at once -----------------------------------

def test_many_configurations_match_the_ones_solved_one_at_a_time(table):
    """Solving a stack of weightings gives what solving each alone gives.

    The configurations themselves may differ by a reflection or a rotation,
    which leaves every distance alone, so this compares the distances.
    """
    sets = [[0], [1], [0, 1], [0, 2, 5], [1, 3]]
    weights = np.stack([table.covered_pairs(s) for s in sets])
    together = smacof_many(table.D, weights, dim=2)
    assert together.shape == (len(sets), len(table.labels), 2)
    for i, one in enumerate(sets):
        alone = smacof(table.D, table.covered_pairs(one), dim=2)
        assert np.allclose(_pairwise(together[i]), _pairwise(alone),
                           atol=1e-8), f"candidate set {one} disagrees"


def test_the_errors_of_many_sets_match_the_errors_scored_alone(table):
    """The batched score is the one ``select`` would have read, set by set."""
    sets = [[0], [1], [0, 1], [0, 2, 5], [1, 3], [2, 4, 6]]
    together = table.reconstruction_errors(sets)
    alone = np.array([table.reconstruction_error(s) for s in sets])
    assert together.shape == (len(sets),)
    assert np.allclose(together, alone, atol=1e-8)


def test_a_round_larger_than_the_chunk_is_scored_in_pieces(table, monkeypatch):
    """A pool of many anchors must not size one array by its candidate count.

    The stacked solve holds about a dozen arrays of ``(C, n, n)``, so a round
    of a large pool would otherwise ask for memory that grows as the fifth
    power of the anchor count.
    """
    import hifuku.charts as charts

    sets = [[0], [1], [0, 1], [0, 2, 5], [1, 3], [2, 4, 6], [3], [4]]
    whole = table.reconstruction_errors(sets)

    widths = []
    original = charts.smacof_many

    def record(D, W, **kw):
        widths.append(len(W))
        return original(D, W, **kw)

    monkeypatch.setattr(charts, "smacof_many", record)
    monkeypatch.setattr(charts, "SMACOF_BATCH", 3)
    in_pieces = table.reconstruction_errors(sets)

    assert max(widths) <= 3, f"a chunk held {max(widths)} candidates"
    assert sum(widths) == len(sets)
    assert np.allclose(in_pieces, whole, atol=1e-12)


def test_a_free_group_leaves_the_stress_equal_and_the_placement_open():
    """A group joined to the rest by no weighted pair sits where it likes.

    The stress never reads those pairs, so moving or turning the group costs
    nothing. Both solvers minimize that stress, so they agree on it; the
    coordinates are not what the weighting fixes, and the two may place the
    free group differently.
    """
    from hifuku.charts import smacof, smacof_many

    n = 7
    rng = np.random.default_rng(4)
    D = rng.uniform(0.5, 2.0, size=(n, n))
    D = (D + D.T) / 2.0
    np.fill_diagonal(D, 0.0)
    W = np.zeros((n, n))
    for i, j in ((0, 1), (0, 2), (1, 2), (3, 6)):
        W[i, j] = W[j, i] = 1.0

    upper = np.triu_indices(n, 1)

    def stress_of(X):
        d = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
        return float((W[upper] * (D[upper] - d[upper]) ** 2).sum())

    alone = smacof(D, W, dim=2)
    stacked = smacof_many(D, W[None], dim=2)[0]

    assert stress_of(stacked) == pytest.approx(stress_of(alone), abs=1e-12)


def test_the_stacked_start_is_the_one_the_single_routine_builds(table):
    """The stacked start reimplements classical scaling and the shortest paths.

    Holding the two together is what keeps a later change to
    ``hifuku.ordination.mds`` from silently leaving this copy behind.
    """
    from hifuku.charts import _starting_configuration, _starting_configurations

    for one in ([0], [1], [0, 1], [0, 2, 5], [1, 3]):
        W = table.covered_pairs(one)
        alone = _starting_configuration(table.D, W, 2, 0)
        stacked = _starting_configurations(table.D, W[None], 2, 0)[0]
        assert np.array_equal(stacked, alone), f"candidate set {one} differs"


def test_an_empty_list_of_sets_is_scored_as_nothing(table):
    """``select`` asks for the scores of whatever remains, which may be none."""
    assert table.reconstruction_errors([]).shape == (0,)
