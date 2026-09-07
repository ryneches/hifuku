import shutil
from pathlib import Path

import h5py
import numpy as np
import pytest

from hifuku.taxa import TaxonTable
from hifuku.tree_io import read_tree
from hifuku.anchor_triangle import AnchorTriangle
from hifuku.archive import Elite, EliteArchive, _set_global_leaf_indices
from hifuku.survey_io import (
    Survey, Chart, AlignmentInfo, SurveyRecord, SurveyPlan, ChartSpec,
    _SCHEMA_VERSION)

_SYNTH = Path(__file__).resolve().parents[1] / "datasets" / "synthetic_2d"

_NWK = {
    "gA": "((A:0.1,B:0.1):0.05,(C:0.1,D:0.1):0.05);",
    "gB": "((A:0.1,C:0.1):0.05,(B:0.1,D:0.1):0.05);",
    "gC": "((A:0.1,D:0.1):0.05,(B:0.1,C:0.1):0.05);",
    "gD": "((A:0.2,B:0.2):0.1,(C:0.2,D:0.2):0.1);",   # distinct from gA by branch lengths
}


def _pool():
    tt = TaxonTable()
    trees = {k: read_tree(v, tt, from_string=True) for k, v in _NWK.items()}
    for t in trees.values():
        _set_global_leaf_indices(t, tt)
    return tt, trees


def _archive(tt, tri, tree, key=(0, 0), logL=-100.0, z=0.05):
    arch = EliteArchive(cell=0.02, origin=0.0, anchors=tri,
                        taxon_table=tt, metric=tri.tree_metric)
    arch.place(key, Elite(logL=logL, tree=tree, z=z))
    return arch


def _survey_single(tt, trees):
    tri = AnchorTriangle.from_anchors(trees["gA"], trees["gB"], trees["gC"])
    pool = [AlignmentInfo(k, trees[k]) for k in ("gA", "gB", "gC")]
    rec = SurveyRecord(gene="gA", archive=_archive(tt, tri, trees["gA"]),
                       history=np.zeros((2, 5)), converged=True, halt_iter=1,
                       model="jc69", n_iters=100, seed=0, device="cpu")
    chart = Chart(triangle=tri, anchors=("gA", "gB", "gC"), surveys=[rec])
    return Survey(taxon_table=tt, alignments=pool, charts=[chart],
                  description="# note", metric_w=tri.tree_metric.w)


def _survey_two_chart(tt, trees):
    tri0 = AnchorTriangle.from_anchors(trees["gA"], trees["gB"], trees["gC"])
    tri1 = AnchorTriangle.from_anchors(trees["gB"], trees["gC"], trees["gD"])
    pool = [AlignmentInfo(k, trees[k]) for k in ("gA", "gB", "gC", "gD")]
    c0 = Chart(tri0, ("gA", "gB", "gC"),
               [SurveyRecord("gA", _archive(tt, tri0, trees["gA"]), np.zeros((2, 5)))])
    c1 = Chart(tri1, ("gB", "gC", "gD"),
               [SurveyRecord("gD", _archive(tt, tri1, trees["gD"]), np.zeros((2, 5)))])
    return Survey(taxon_table=tt, alignments=pool, charts=[c0, c1],
                  metric_w=tri0.tree_metric.w)


def build_tiny_survey():
    """A small three-gene single-chart survey, for the CLI inspect test."""
    tt, trees = _pool()
    tri = AnchorTriangle.from_anchors(trees["gA"], trees["gB"], trees["gC"])
    pool = [AlignmentInfo(k, trees[k]) for k in ("gA", "gB", "gC")]
    surveys = [SurveyRecord(gene=k, archive=_archive(tt, tri, trees[k], key=(i, 0),
                                                     logL=-100.0 - i),
                            history=np.zeros((2, 5)), converged=True, halt_iter=1)
               for i, k in enumerate(("gA", "gB", "gC"))]
    chart = Chart(tri, ("gA", "gB", "gC"), surveys)
    return Survey(taxon_table=tt, alignments=pool, charts=[chart],
                  description="hello", metric_w=tri.tree_metric.w)


def test_the_distance_correction_survives_a_round_trip(tmp_path):
    """A capped pair is recorded, so a reader can judge the tree that came out.

    Neighbor joining wants an additive matrix, and a capped pair is neither its
    own distance nor an additive estimate of it.  How many were capped, which
    ones, and what the distances around them looked like are properties of the
    analysis rather than of the run, so they belong in the file.
    """
    from hifuku.nj import DistanceCorrectionStats

    tt, trees = _pool()
    survey = _survey_single(tt, trees)
    survey.alignments[0].correction = DistanceCorrectionStats(
        model="kimura_1983", p_saturating=0.8541019662496846,
        n_taxa=61, n_taxa_dropped=7, n_pairs=1830, n_saturated=448,
        saturated_pairs=np.array([[0, 1], [2, 7], [3, 9]], dtype=np.int32),
        cap=10.0, d_median=1.91, d_p95=3.90, d_max=9.45)
    out = tmp_path / "s.h5"
    survey.save(out)

    got = Survey.load(out).alignments[0].correction
    assert got.model == "kimura_1983"
    assert (got.n_taxa, got.n_pairs, got.n_saturated) == (61, 1830, 448)
    assert got.n_taxa_dropped == 7
    assert got.cap == 10.0
    assert (got.d_median, got.d_p95, got.d_max) == (1.91, 3.90, 9.45)
    assert got.p_saturating == pytest.approx(0.8541019662496846)
    np.testing.assert_array_equal(got.saturated_pairs,
                                  [[0, 1], [2, 7], [3, 9]])
    assert got.saturated_fraction == pytest.approx(448 / 1830)


def test_an_alignment_with_no_correction_recorded_reads_as_none(tmp_path):
    """None separates a run that did not record this from one that capped none.

    A file written before the statistics existed carries no group, and a zero
    count would claim the correction inverted every pair.
    """
    tt, trees = _pool()
    survey = _survey_single(tt, trees)
    assert survey.alignments[0].correction is None
    out = tmp_path / "s.h5"
    survey.save(out)
    with h5py.File(out, "r") as f:
        assert "distance_correction" not in f["sequence_alignments/0"]
    assert Survey.load(out).alignments[0].correction is None


def test_round_trip_single_chart(tmp_path):
    tt, trees = _pool()
    survey = _survey_single(tt, trees)
    out = tmp_path / "s.h5"
    survey.save(out)

    with h5py.File(out, "r") as f:
        assert int(f.attrs["schema_version"]) == _SCHEMA_VERSION
        assert "ordinations" in f          # present and empty

    loaded = Survey.load(out)
    assert loaded.description == "# note"
    assert len(loaded.charts) == 1
    chart = loaded.charts[0]
    assert chart.anchors == ("gA", "gB", "gC")
    assert chart.genes == ["gA"]

    arch = loaded.archive("gA")
    assert arch.n_filled == 1
    (key,) = list(arch.keys)
    assert abs(arch.elites[key].logL - (-100.0)) < 1e-9
    assert arch.tree_at(key).n_leaves == 4
    assert arch.tree_at(key).as_newick() == trees["gA"].as_newick()


def test_surveyed_gene_decoupled_from_anchor(tmp_path):
    tt, trees = _pool()
    tri = AnchorTriangle.from_anchors(trees["gA"], trees["gB"], trees["gC"])
    pool = [AlignmentInfo(k, trees[k]) for k in ("gA", "gB", "gC", "gD")]
    rec = SurveyRecord(gene="gD", archive=_archive(tt, tri, trees["gD"]),
                       history=np.zeros((2, 5)), converged=True, halt_iter=1)
    chart = Chart(triangle=tri, anchors=("gA", "gB", "gC"), surveys=[rec])
    survey = Survey(taxon_table=tt, alignments=pool, charts=[chart],
                    metric_w=tri.tree_metric.w)
    out = tmp_path / "s.h5"
    survey.save(out)

    loaded = Survey.load(out)
    chart = loaded.charts[0]
    assert chart.anchors == ("gA", "gB", "gC")   # anchors unchanged
    assert chart.genes == ["gD"]                 # surveyed gene is NOT an anchor
    assert "gD" in [a.label for a in loaded.alignments]
    assert loaded.archive("gD").tree_at((0, 0)).as_newick() == trees["gD"].as_newick()


def test_multi_chart_distinct_gene_subsets(tmp_path):
    tt, trees = _pool()
    survey = _survey_two_chart(tt, trees)
    out = tmp_path / "s.h5"
    survey.save(out)

    loaded = Survey.load(out)
    assert len(loaded.charts) == 2
    assert loaded.charts[0].genes == ["gA"]
    assert loaded.charts[1].genes == ["gD"]
    assert loaded.charts[1].anchors == ("gB", "gC", "gD")


def test_frame_lists_every_elite():
    tt, trees = _pool()
    df = _survey_two_chart(tt, trees).frame()
    assert {"gene", "chart", "i", "j", "lam1", "lam2", "logL", "z"}.issubset(df.columns)
    assert len(df) == 2                        # one elite per survey, two surveys
    assert set(df["gene"]) == {"gA", "gD"}
    assert set(df["chart"]) == {0, 1}


def test_cloud_unions_elite_trees_with_provenance():
    tt, trees = _pool()
    pts = _survey_two_chart(tt, trees).cloud()
    assert len(pts) == 2                        # union of the two surveys' elites
    assert {p.gene for p in pts} == {"gA", "gD"}
    assert {p.chart for p in pts} == {0, 1}
    assert all(p.tree.n_leaves == 4 for p in pts)   # trees materialize


def test_resolve_backend_rejects_unknown_device():
    from hifuku.survey_io import _resolve_backend
    with pytest.raises(ValueError):
        _resolve_backend("gpi")         # a typo must fail loudly, not run on CPU


def test_resolve_backend_gpu_aliases_cuda():
    from hifuku.survey_io import _resolve_backend
    pytest.importorskip("numba.cuda")
    from hifuku.gpu_backend import CudaBackend
    assert isinstance(_resolve_backend("gpu"), CudaBackend)
    assert isinstance(_resolve_backend("cuda"), CudaBackend)


def test_resolve_backend_cpu_selects_the_host_engine():
    from hifuku.survey_io import _resolve_backend
    from hifuku.cpu_backend import CpuBackend
    assert isinstance(_resolve_backend("cpu"), CpuBackend)


def test_a_device_parameter_on_a_cpu_run_raises():
    """A setting that would do nothing is an error, not a silent no-op."""
    from hifuku.survey_io import _resolve_backend
    with pytest.raises(ValueError, match="extent"):
        _resolve_backend("cpu", {"extent": 6.0})


@pytest.mark.skipif(not (_SYNTH / "geneA.fasta").exists(),
                    reason="synthetic dataset absent")
def test_run_surveys_pool_on_cpu_engine(tmp_path):
    # A fourth alignment (a copy of geneA) so a gene is surveyed off its anchors.
    geneD = tmp_path / "geneD.fasta"
    shutil.copy(_SYNTH / "geneA.fasta", geneD)
    plan = SurveyPlan(
        sequence_alignments={
            "geneA": str(_SYNTH / "geneA.fasta"),
            "geneB": str(_SYNTH / "geneB.fasta"),
            "geneC": str(_SYNTH / "geneC.fasta"),
            "geneD": str(geneD),
        },
        charts=[ChartSpec(anchors=("geneA", "geneB", "geneC"),
                          genes=["geneA", "geneD"])],
        model="jc69", w=0.5,
        params={"cell": 0.05, "n_iters": 3000, "seed": 0, "converge": False},
    )

    survey = Survey.run(plan, device="cpu")

    assert len(survey.charts) == 1
    chart = survey.charts[0]
    assert chart.anchors == ("geneA", "geneB", "geneC")
    assert chart.genes == ["geneA", "geneD"]        # geneD surveyed off its anchors
    assert survey.n_taxa == 8
    assert survey.archive("geneD").n_filled > 0     # real engine produced elites

    out = tmp_path / "s.h5"
    survey.save(out)
    assert Survey.load(out).charts[0].genes == ["geneA", "geneD"]
