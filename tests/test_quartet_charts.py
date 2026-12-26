"""Tests for chart search, gene assignment and the anchor distances on the
placement taxa of each gene under the quartet metric.

A quartet framework computes its scale constant k_F from the anchor tree of
every gene before the chart search, measures each anchor pair on the sample
of the taxa that pair shares, and gates a pair by the Cantelli quality floor.
Each gene is then placed on the sample of the taxa it shares with all three
anchors of a chart, and the three anchor distances are measured again on the
same sample, so the gene's trees and the anchors embed together in the plane.

Branch-score frameworks do not change.
"""
from __future__ import annotations

import copy
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from hifuku.alignment import load_alignment
from hifuku.anchor_triangle import (AnchorTriangle, PlacementFloorError,
                                    anchor_assessments, anchor_distances,
                                    anchors_on_placement_taxa)
from hifuku.archive import _set_global_leaf_indices, locate_tree
from hifuku.charts import (PlacementFloorWarning, _chart_misfit, assign_genes,
                           chart_table, placement_refusals)
from hifuku.constants import ARCHIVE_CELL, QUARTET_MIN_TAXA
from hifuku.framework import Framework, FrameworkSpec
from hifuku.framework_search import search_frameworks
from hifuku.metric import BranchScoreMetric, QuartetMetric, QuartetSample
from hifuku.metric.quartet import placement_sample, placement_taxa
from hifuku.nj import nj_tree
from hifuku.taxa import TaxonTable

from tests.fixture_inputs import NCLDV_MARKERS
from tests.test_quartet_metric import make_tree

ROOT = Path(__file__).resolve().parents[1]
GTDB_AR = (ROOT / "studies" / "gtdb-archaea" / "results_download"
           / "20260902T054852Z" / "ar")

needs_markers = pytest.mark.skipif(not (NCLDV_MARKERS / "capsid.faa").exists(),
                                   reason="NCLDV marker fixtures absent")


# -- helpers ----------------------------------------------------------------

def taxa_of(tree):
    return {int(v) for v in tree.global_leaf_indices[:tree.n_leaves]}


def restricted(tree, keep, table):
    """The tree cut to the global taxa in ``keep``, keyed to ``table``."""
    labels = [table.labels[g] for g in sorted(keep & taxa_of(tree))]
    out = tree.restrict(labels)
    _set_global_leaf_indices(out, table)
    return out


def negative_eigen_mass(D) -> float:
    """The share of the absolute eigenvalue mass of -J D^2 J / 2 below zero."""
    n = len(D)
    J = np.eye(n) - 1.0 / n
    values = np.linalg.eigvalsh(-0.5 * J @ (D ** 2) @ J)
    return float(-values[values < 0].sum() / np.abs(values).sum())


def perturbed(tree, rng, scale=0.3):
    """A copy of the tree with each edge length multiplied by a random factor."""
    out = copy.deepcopy(tree)
    out.edge_len = tree.edge_len * rng.lognormal(0.0, scale, tree.edge_len.size)
    return out


def chart_of(metric, r1, r2, r3):
    """A chart on three anchors with no pair gate, from the plain constructor."""
    from hifuku.anchor_triangle import embed_anchor_triangle
    d12, d13, d23 = (metric.distance(r1, r2), metric.distance(r1, r3),
                     metric.distance(r2, r3))
    P1, P2, P3 = embed_anchor_triangle(d12, d13, d23)
    dist = np.array([[0.0, d12, d13], [d12, 0.0, d23], [d13, d23, 0.0]])
    return AnchorTriangle(P1=P1, P2=P2, P3=P3, r1=r1, r2=r2, r3=r3,
                          dist=dist, qual=np.ones((3, 3)), metric=metric)


def placement_matrix(triangle, trees, metric):
    """Distances among the three anchors and ``trees``, on one metric."""
    points = [triangle.r1, triangle.r2, triangle.r3, *trees]
    n = len(points)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            D[i, j] = D[j, i] = metric.distance(points[i], points[j])
    return D


@pytest.fixture(scope="module")
def markers():
    """Six NCLDV marker trees on one namespace, with their labels."""
    return load_markers()


def load_markers():
    """Six NCLDV marker trees on a new namespace, with their labels."""
    tt = TaxonTable()
    labels = ["capsid", "dnapol", "pATPase", "rnapol1", "rnapol2", "vltf3"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        trees = [nj_tree(load_alignment(str(NCLDV_MARKERS / f"{l}.faa"), tt),
                         tt, label=l) for l in labels]
    return tt, trees, labels


@pytest.fixture(scope="module")
def synthetic():
    """Five random trees on 40 taxa, two of them near copies of the first."""
    rng = np.random.default_rng(11)
    table = TaxonTable()
    base = make_tree(40, rng, table, zero_fraction=0.0)
    trees = [base, perturbed(base, rng, 0.2), perturbed(base, rng, 0.4),
             make_tree(40, rng, table, zero_fraction=0.0),
             make_tree(40, rng, table, zero_fraction=0.0)]
    return table, trees


# -- the distance without the quality -----------------------------------------

def test_branch_score_distance_is_the_distance_of_a_call(synthetic):
    _table, trees = synthetic
    metric = BranchScoreMetric(w=0.5)
    assert metric.distance(trees[0], trees[3]) == metric(trees[0], trees[3])[0]


def test_misfit_and_placement_do_not_compute_the_quality(synthetic, monkeypatch):
    """A caller that discards the quality calls distance(), which skips E0."""
    table, trees = synthetic
    metric = QuartetMetric.from_anchors(trees)
    triangle = chart_of(metric, trees[0], trees[1], trees[3])

    def refuse(self, t1, t2):
        raise AssertionError("the quality was computed")

    monkeypatch.setattr(QuartetMetric, "__call__", refuse)
    monkeypatch.setattr(QuartetMetric, "assess", refuse)
    locate_tree(trees[2], table, anchors_on_placement_taxa(triangle, trees[2]))
    assert np.isfinite(_chart_misfit(trees[2], triangle, metric))


def test_locate_tree_refuses_anchor_distances_not_on_the_placement_taxa(synthetic):
    table, trees = synthetic
    metric = QuartetMetric.from_anchors(trees, n=2000)
    chart = chart_of(metric, trees[0], trees[1], trees[3])
    with pytest.raises(ValueError, match="anchors_on_placement_taxa"):
        locate_tree(trees[2], table, chart)
    order = sorted(taxa_of(trees[0]))
    other = restricted(trees[4], set(order[3:]), table)
    with pytest.raises(ValueError, match="anchors_on_placement_taxa"):
        locate_tree(trees[2], table, anchors_on_placement_taxa(chart, other))
    locate_tree(trees[2], table, anchors_on_placement_taxa(chart, trees[2]))


# -- reading each tree once -------------------------------------------------------

def test_distance_matrix_is_the_pairwise_distance_bit_for_bit(synthetic):
    table, trees = synthetic
    metric = QuartetMetric.from_anchors(trees, n=3000, rho=0.3)
    order = sorted(taxa_of(trees[0]))
    on_sample = metric.with_sample(QuartetSample(order[2:], n=3000))
    D = on_sample.distance_matrix(trees)
    for i in range(len(trees)):
        assert D[i, i] == 0.0
        for j in range(len(trees)):
            if i != j:
                assert D[i, j] == on_sample.distance(trees[i], trees[j])


def test_each_tree_is_read_once_on_a_sample(synthetic, monkeypatch):
    import hifuku.metric.quartet as qm
    _table, trees = synthetic
    metric = QuartetMetric.from_anchors(trees, n=2000)
    on_sample = metric.with_sample(QuartetSample(sorted(taxa_of(trees[0])),
                                                 n=2000))
    original, calls = qm.quartet_columns, []

    def counted(tree, quartets):
        calls.append(id(tree))
        return original(tree, quartets)

    monkeypatch.setattr(qm, "quartet_columns", counted)
    store = {}
    first = on_sample.distance_matrix(trees[:4], store)
    assert sorted(calls) == sorted(id(t) for t in trees[:4])
    calls.clear()
    second = on_sample.distance_matrix(trees[1:], store)
    assert calls == [id(trees[4])]
    assert second[0, 1] == first[1, 2]


@needs_markers
def test_a_search_measures_each_gene_on_each_chart_once(markers, monkeypatch):
    """The pools of a search share one store of misfits."""
    import hifuku.charts as charts
    _tt, trees, labels = markers
    metric = QuartetMetric.from_anchors(trees, n=2000)
    original, seen = charts._chart_misfit, []

    def counted(tree, triangle, metric, **kwargs):
        seen.append((id(triangle.r1), id(triangle.r2), id(triangle.r3),
                     id(tree)))
        return original(tree, triangle, metric, **kwargs)

    monkeypatch.setattr(charts, "_chart_misfit", counted)
    search_frameworks(trees, labels, metric, k=4, draws=8, seed=0)
    assert seen
    assert len(seen) == len(set(seen))


# -- the placement sample -------------------------------------------------------

def test_placement_taxa_are_shared_with_all_three_anchors(synthetic):
    table, trees = synthetic
    full = taxa_of(trees[0])
    order = sorted(full)
    anchors = [restricted(trees[0], set(order[:36]), table),
               restricted(trees[1], set(order[2:]), table),
               restricted(trees[3], set(order[1:39]), table)]
    gene = set(order[3:])
    expected = tuple(sorted(gene & set(order[2:36])))
    assert placement_taxa(gene, anchors) == expected
    sample = placement_sample(gene, anchors, n=500, salt=3)
    assert isinstance(sample, QuartetSample)
    assert sample.taxa == expected
    assert len(sample) == 500


def test_placement_sample_is_none_below_the_floor(synthetic):
    table, trees = synthetic
    order = sorted(taxa_of(trees[0]))
    gene = set(order[:QUARTET_MIN_TAXA - 1])
    assert placement_sample(gene, trees[:3]) is None
    gene = set(order[:QUARTET_MIN_TAXA])
    assert placement_sample(gene, trees[:3]) is not None


# -- the anchor distances on the placement taxa -----------------------------------

def test_the_anchors_are_measured_on_the_placement_sample_of_the_gene(synthetic):
    table, trees = synthetic
    metric = QuartetMetric.from_anchors(trees, n=2000)
    chart = chart_of(metric, trees[0], trees[1], trees[3])
    order = sorted(taxa_of(trees[0]))
    gene = restricted(trees[2], set(order[5:]), table)
    tri = anchors_on_placement_taxa(chart, gene)
    sample = placement_sample(taxa_of(gene), (trees[0], trees[1], trees[3]),
                              n=metric.n, salt=metric.salt)
    on_sample = metric.with_sample(sample)
    assert tri.tree_metric.sample.taxa == sample.taxa
    assert np.array_equal(tri.tree_metric.sample.quartets, sample.quartets)
    assert tri.tree_metric.k == metric.k
    assert tri.dist[0, 1] == on_sample.distance(trees[0], trees[1])
    assert tri.dist[0, 2] == on_sample.distance(trees[0], trees[3])
    assert tri.dist[1, 2] == on_sample.distance(trees[1], trees[3])
    assert (tri.r1, tri.r2, tri.r3) == (chart.r1, chart.r2, chart.r3)


def test_the_placement_taxa_of_a_branch_score_chart_give_the_chart(synthetic):
    _table, trees = synthetic
    chart = chart_of(BranchScoreMetric(w=0.5), trees[0], trees[1], trees[3])
    assert anchors_on_placement_taxa(chart, trees[2]) is chart


def test_gene_below_the_floor_is_refused_by_name(synthetic):
    """A gene below the placement floor is refused, and the message names the
    gene, the chart and the number of placement taxa."""
    table, trees = synthetic
    metric = QuartetMetric.from_anchors(trees, n=2000)
    chart = chart_of(metric, trees[0], trees[1], trees[3])
    order = sorted(taxa_of(trees[0]))
    gene = restricted(trees[2], set(order[:20]), table)
    with pytest.raises(PlacementFloorError) as caught:
        anchors_on_placement_taxa(chart, gene, gene_label="geneX",
                                  chart_label="chartY")
    message = str(caught.value)
    assert "geneX" in message and "chartY" in message
    assert "20 taxa" in message and str(QUARTET_MIN_TAXA) in message
    assert caught.value.count == 20


def _defects_under_a_presence_pattern(table, trees, presence):
    """Negative eigenvalue mass of the anchor distances on the placement taxa
    of each gene, with its trees.

    ``presence[g]`` is the set of taxa that gene g holds.  Genes 0, 1, 2 are
    the anchors.  Each other gene is placed with three perturbed copies of its
    tree, which stand for walkers.
    """
    rng = np.random.default_rng(5)
    pruned = [restricted(t, presence[g], table) for g, t in enumerate(trees)]
    metric = QuartetMetric.from_anchors(pruned, n=4096)
    chart = AnchorTriangle(
        P1=np.zeros(2), P2=np.zeros(2), P3=np.zeros(2),
        r1=pruned[0], r2=pruned[1], r3=pruned[2],
        dist=np.zeros((3, 3)), qual=np.ones((3, 3)), metric=metric)
    masses = []
    for gene in pruned[3:]:
        tri = anchors_on_placement_taxa(chart, gene)
        walkers = [gene] + [perturbed(gene, rng) for _ in range(3)]
        D = placement_matrix(tri, walkers, tri.tree_metric)
        assert np.array_equal(D[:3, :3], tri.dist)
        masses.append(negative_eigen_mass(D))
    return masses


def test_placement_distances_are_euclidean_under_a_synthetic_presence_pattern():
    rng = np.random.default_rng(2)
    table = TaxonTable()
    base = make_tree(60, rng, table, zero_fraction=0.0)
    trees = [base] + [perturbed(base, rng, 0.5) for _ in range(2)] \
        + [make_tree(60, rng, table, zero_fraction=0.0) for _ in range(3)]
    taxa = sorted(taxa_of(base))
    presence = [{t for t in taxa if rng.random() > 0.15} for _ in trees]
    masses = _defects_under_a_presence_pattern(table, trees, presence)
    assert max(masses) <= 1e-12


def _gtdb_presence(n_markers: int):
    """Presence rows of the first GTDB archaeal markers, as {genome: held}."""
    rows = []
    for path in sorted(GTDB_AR.glob("*.faa"))[:n_markers]:
        seqs, name, buf = {}, None, []
        for line in path.open():
            if line.startswith(">"):
                if name is not None:
                    seqs[name] = "".join(buf)
                name, buf = line[1:].strip(), []
            else:
                buf.append(line.strip())
        if name is not None:
            seqs[name] = "".join(buf)
        rows.append({g: s.count("-") < len(s) for g, s in seqs.items()})
    return rows


@pytest.mark.skipif(not GTDB_AR.is_dir(), reason="GTDB archaeal markers absent")
def test_placement_distances_are_euclidean_under_the_gtdb_presence_pattern():
    """The presence of six GTDB markers on 80 genomes, copied onto six genes."""
    rows = _gtdb_presence(6)
    rng = np.random.default_rng(9)
    genomes = sorted(set().union(*rows))
    picked = rng.choice(len(genomes), size=80, replace=False)
    table = TaxonTable()
    base = make_tree(80, rng, table, zero_fraction=0.0)
    trees = [base] + [perturbed(base, rng, 0.5) for _ in range(2)] \
        + [make_tree(80, rng, table, zero_fraction=0.0) for _ in range(3)]
    taxa = sorted(taxa_of(base))
    presence = [{t for t, col in zip(taxa, picked)
                 if row.get(genomes[col], False)} for row in rows]
    assert min(len(p) for p in presence) >= QUARTET_MIN_TAXA
    assert any(len(p) < len(taxa) for p in presence)
    masses = _defects_under_a_presence_pattern(table, trees, presence)
    assert max(masses) <= 1e-12


# -- the pair gate ------------------------------------------------------------------

def test_quartet_triangle_gates_each_pair_by_the_quality_floor(synthetic):
    _table, trees = synthetic
    metric = QuartetMetric.from_anchors(trees, n=2000)
    # Two unrelated random trees on the same taxa fall below the floor.
    assert not metric.assess(trees[3], trees[4]).passes
    with pytest.raises(ValueError, match="quality floor"):
        AnchorTriangle.from_anchors(trees[0], trees[3], trees[4], metric=metric)


def test_quartet_triangle_stores_the_quality_of_each_pair(synthetic):
    _table, trees = synthetic
    metric = QuartetMetric.from_anchors(trees, n=2000)
    near = [trees[0], trees[1], trees[2]]
    assessed = [metric.assess(near[i], near[j]) for i, j in ((0, 1), (0, 2), (1, 2))]
    if not all(a.passes for a in assessed):
        pytest.skip("the three near copies do not pass the floor on this draw")
    try:
        tri = AnchorTriangle.from_anchors(*near, metric=metric)
    except ValueError as exc:
        assert "Triangle quality" in str(exc)
        return
    assert tri.tree_metric is metric
    assert tri.dist[0, 1] == assessed[0].distance
    assert tri.qual[0, 1] == assessed[0].quality


def test_anchor_assessments_give_the_floor_of_each_pair(synthetic):
    _table, trees = synthetic
    metric = QuartetMetric.from_anchors(trees, n=2000)
    D, B, F = anchor_assessments(trees, metric)
    a = metric.assess(trees[0], trees[3])
    assert (D[0, 3], B[0, 3], F[0, 3]) == (a.distance, a.quality, a.floor)
    assert np.all(np.diag(F) == 0.0)
    D2, B2 = anchor_distances(trees, metric)
    assert np.array_equal(D, D2) and np.array_equal(B, B2)


def test_branch_score_assessments_have_no_floor(synthetic):
    _table, trees = synthetic
    metric = BranchScoreMetric(w=0.5)
    D, B, F = anchor_assessments(trees, metric)
    assert F is None
    D2, B2 = anchor_distances(trees, metric)
    assert np.array_equal(D, D2) and np.array_equal(B, B2)


def test_chart_selection_reads_the_quartet_floor_and_not_b_frac(synthetic):
    _table, trees = synthetic
    metric = QuartetMetric.from_anchors(trees, n=2000)
    labels = [f"g{i}" for i in range(5)]
    table = chart_table(trees, labels, metric)
    assert table.floor is not None
    passes = table.B > table.floor
    chosen = table.select(b_frac_min=0.0, q_min=0.0)
    for row in chosen:
        a, b, c = table.triples[row]
        assert passes[a, b] and passes[a, c] and passes[b, c]


def test_branch_score_table_has_no_floor(synthetic):
    _table, trees = synthetic
    table = chart_table(trees, [f"g{i}" for i in range(5)],
                        BranchScoreMetric(w=0.5))
    assert table.floor is None


# -- assignment ---------------------------------------------------------------------

def test_a_gene_below_the_floor_is_not_placed_and_the_assignment_says_so(synthetic):
    table, trees = synthetic
    metric = QuartetMetric.from_anchors(trees, n=2000)
    order = sorted(taxa_of(trees[0]))
    short = restricted(trees[2], set(order[:22]), table)
    labels = ["a0", "a1", "a2", "a3", "a4"]
    tab = chart_table(trees, labels, metric, genes=["a1", "short"],
                      gene_trees=[trees[1], short])
    rows = np.arange(tab.triples.shape[0])
    measured = tab.misfit(rows)
    assert np.all(np.isnan(measured[1]))
    refusals = placement_refusals(tab, rows)
    assert {(gene, count) for gene, _chart, count in refusals} == {("short", 22)}
    usable = rows[np.isfinite(measured[0])][:1]
    with pytest.warns(PlacementFloorWarning) as record:
        with pytest.raises(ValueError, match="'short' does not fit"):
            assign_genes(tab, usable)
    text = str(record[0].message)
    chart = "+".join(tab.labels[i] for i in tab.triples[usable[0]])
    assert "'short'" in text and chart in text and "22 taxa" in text


# -- the scale constant ---------------------------------------------------------------

def test_the_scale_constant_names_a_star_anchor(synthetic):
    table, trees = synthetic
    import copy
    star = copy.deepcopy(trees[3])
    internal = np.ones(star.n_nodes, dtype=bool)
    internal[:star.n_leaves] = False
    star.edge_len = np.where(internal, 0.0, star.edge_len)
    with pytest.raises(ValueError, match="'starry'"):
        QuartetMetric.from_anchors([trees[0], star],
                                   labels=["fine", "starry"], n=500)


@needs_markers
def test_quartet_framework_computes_k_before_the_search_and_stores_it(markers,
                                                                      tmp_path,
                                                                      monkeypatch):
    import hifuku.metric.quartet as qm
    tt, trees, labels = markers
    # 2000 quartets, not the default 16 384: the search still places every
    # gene, and this test checks where k comes from, not the sample size.
    metric = QuartetMetric.from_anchors(trees, n=2000, labels=labels)
    result = search_frameworks(trees, labels, metric, k=4, draws=3, seed=0)
    spec = FrameworkSpec(
        alignments={l: str(NCLDV_MARKERS / f"{l}.faa") for l in labels},
        charts=result.anchors, model="LG", metric="quartet",
        quartet_k=metric.k, quartet_n=metric.n)

    def refuse(*args, **kwargs):
        raise AssertionError("the build computed k_F again")

    with monkeypatch.context() as patch:
        patch.setattr(qm, "scale_constant", refuse)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            framework = Framework.build(spec)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        computed = Framework.build(replace(spec, quartet_k=None))
    assert computed.quartet_k == metric.k
    assert computed.digest() == framework.digest()
    assert framework.metric == "quartet"
    assert framework.quartet_k == metric.k
    for chart, anchors in zip(framework.charts, result.anchors):
        assert chart.triangle.tree_metric == framework.tree_metric()
        i, j = labels.index(anchors[0]), labels.index(anchors[1])
        a = metric.assess(trees[i], trees[j])
        assert chart.triangle.dist[0, 1] == a.distance

    # The anchors of each chart are measured on the placement taxa of each
    # placed gene, on its sample of N_g quartets.
    from hifuku.anchor_triangle import quartet_sample_size
    for chart_index, genes in enumerate(result.genes):
        for gene in genes:
            n = quartet_sample_size(ARCHIVE_CELL, framework.charts[chart_index].triangle,
                                    framework.alignment(gene).nj_tree,
                                    framework.taxon_table, warn=False)
            tri = framework.anchors_on_placement_taxa(chart_index, gene, n=n)
            assert len(tri.tree_metric.sample) == n
            assert tri.tree_metric.sample is not None
            assert np.all(np.isfinite(tri.dist))

    import h5py
    path = tmp_path / "f.h5"
    with h5py.File(path, "w") as fh:
        framework.write(fh.create_group("framework"))
    with h5py.File(path, "r") as fh:
        back = Framework.read(fh["framework"])
    assert back.digest() == framework.digest()
    assert back.quartet_k == metric.k


@needs_markers
def test_the_order_of_the_alignments_does_not_change_the_framework():
    """Framework.build reads the alignments in sorted label order, which
    fixes the global taxon indices, the quartet samples and so k_F."""
    labels = ["capsid", "dnapol", "pATPase", "rnapol1", "rnapol2", "vltf3"]
    charts = [("capsid", "dnapol", "rnapol1")]
    built = []
    for order in (labels, labels[::-1]):
        spec = FrameworkSpec(
            alignments={l: str(NCLDV_MARKERS / f"{l}.faa") for l in order},
            charts=charts, metric="quartet")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            built.append(Framework.build(spec))
    assert built[0].quartet_k == built[1].quartet_k
    assert built[0].digest() == built[1].digest()
    assert list(built[0].taxon_table.labels) == list(built[1].taxon_table.labels)


@needs_markers
def test_a_search_names_a_gene_with_too_few_taxa(markers):
    tt, trees, labels = markers
    metric = QuartetMetric.from_anchors(trees, labels=labels)
    order = sorted(taxa_of(trees[0]))
    short = restricted(trees[0], set(order[:20]), tt)
    with pytest.raises(ValueError, match=r"'short' \(20 taxa\)"):
        search_frameworks(trees, labels, metric, k=4, draws=2, seed=0,
                          genes=labels + ["short"],
                          gene_trees=trees + [short])


@needs_markers
def test_a_search_with_no_usable_pool_names_the_unplaced_genes():
    """A gene with enough taxa, of which too few are shared with the anchors
    of any chart, leaves every pool unusable, and the error names it."""
    # A namespace of its own, because the test adds taxa to it.
    tt, trees, labels = load_markers()
    # 2000 quartets, not the default 16 384: the pool check reads taxon
    # counts, which do not depend on the sample size.
    metric = QuartetMetric.from_anchors(trees, n=2000, labels=labels)
    rng = np.random.default_rng(3)
    # 30 taxa of the namespace that the anchors hold, and 30 that no anchor
    # holds, so the gene shares at most 30 taxa with any anchor triple.
    held = set().union(*(taxa_of(t) for t in trees))
    outside = [f"outside{i}" for i in range(30)]
    inside = [tt.labels[g] for g in sorted(held)[:20]]
    from tests.test_quartet_metric import newick, random_topology
    names = inside + outside
    text = newick(random_topology(len(names), rng),
                  lambda leaf: float(rng.exponential(0.1)))
    for i in reversed(range(len(names))):
        text = text.replace(f"t{i}:", f"{names[i]}:")
    for name in outside:
        tt.require(name)
    from hifuku.tree_io import read_tree
    odd = read_tree(text, tt, from_string=True)
    _set_global_leaf_indices(odd, tt)
    with pytest.raises(ValueError, match="'odd'"):
        search_frameworks(trees, labels, metric, k=4, draws=2, seed=0,
                          genes=labels + ["odd"], gene_trees=trees + [odd])


@needs_markers
def test_quartet_search_runs_end_to_end(markers):
    _tt, trees, labels = markers
    # 2000 quartets, not the default 16 384: the search still places every
    # gene, and this test checks placement and repeatability, not the sample.
    metric = QuartetMetric.from_anchors(trees, n=2000, labels=labels)
    result = search_frameworks(trees, labels, metric, k=4, draws=4, seed=3)
    placed = sorted(g for genes in result.genes for g in genes)
    assert placed == sorted(labels)
    again = search_frameworks(trees, labels, metric, k=4, draws=4, seed=3)
    assert again.anchors == result.anchors and again.genes == result.genes
    assert again.score == result.score


# -- the spec -------------------------------------------------------------------------

def test_a_quartet_spec_round_trips_through_toml(tmp_path):
    spec = FrameworkSpec(alignments={"a": "a.fa", "b": "b.fa", "c": "c.fa"},
                         charts=[("a", "b", "c")], metric="quartet",
                         quartet_rho=0.25, quartet_n=4096, quartet_salt=7,
                         quartet_k=13.592045595655819)
    path = tmp_path / "f.toml"
    spec.to_toml(path)
    back = FrameworkSpec.from_toml(path)
    assert back == spec
    assert back.quartet_k == 13.592045595655819
    spec = replace(spec, quartet_k=None)
    spec.to_toml(path)
    assert FrameworkSpec.from_toml(path).quartet_k is None


def test_a_branch_score_spec_writes_no_metric_line():
    spec = FrameworkSpec(alignments={"a": "a.fa", "b": "b.fa", "c": "c.fa"},
                         charts=[("a", "b", "c")], metric="branch_score")
    lines = spec.as_toml_lines()
    assert not any(line.startswith(("metric", "quartet")) for line in lines)


def test_a_spec_refuses_an_unknown_metric():
    with pytest.raises(ValueError, match="unknown tree metric"):
        FrameworkSpec(alignments={"a": "a.fa", "b": "b.fa", "c": "c.fa"},
                      charts=[("a", "b", "c")], metric="splits")
