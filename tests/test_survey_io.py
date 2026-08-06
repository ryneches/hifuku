import h5py
import numpy as np

from hifuku import survey_io
from hifuku.survey_io import save_survey, _SCHEMA_VERSION, load_survey
from hifuku.archive import EliteArchive


def _tiny_survey(tmp_path):
    """Build a 3-gene chart + 3 tiny archives on 4-taxon trees."""
    from hifuku.taxa import TaxonTable
    from hifuku.tree_io import read_tree
    from hifuku.anchor_triangle import AnchorTriangle
    from hifuku.archive import Elite, EliteArchive, ArchiveResult

    tt = TaxonTable()
    nwks = ["((A:0.1,B:0.1):0.05,(C:0.1,D:0.1):0.05);",
            "((A:0.1,C:0.1):0.05,(B:0.1,D:0.1):0.05);",
            "((A:0.1,D:0.1):0.05,(B:0.1,C:0.1):0.05);"]
    r = [read_tree(n, tt, from_string=True) for n in nwks]
    from hifuku.archive import _set_global_leaf_indices
    for t in r:
        _set_global_leaf_indices(t, tt)
    tri = AnchorTriangle.from_anchors(r[0], r[1], r[2])

    results = []
    for gi in range(3):
        arch = EliteArchive(cell=tri.dist[0, 1] * 0 + 0.02, origin=0.0,
                            anchors=tri, taxon_table=tt, metric=tri.tree_metric)
        arch.place((gi, 0), Elite(logL=-100.0 - gi, tree=r[gi], z=0.05))
        results.append(ArchiveResult(archive=arch,
                                     history=np.zeros((2, 5)),
                                     converged=True, halt_iter=1))
    return tt, tri, r, results


def test_save_survey_writes_schema(tmp_path):
    tt, tri, r, results = _tiny_survey(tmp_path)
    out = tmp_path / "s.h5"
    save_survey(out, taxon_table=tt, triangle=tri,
                gene_labels=["gA", "gB", "gC"],
                alignment_paths=[None, None, None],
                results=results, model_label="jc69", device="cpu",
                seed=0, n_iters=100, description="# note", author="ada")
    with h5py.File(out, "r") as f:
        assert int(f.attrs["schema_version"]) == _SCHEMA_VERSION
        assert str(f.attrs["field_type"]) == "survey"
        assert f.attrs["n_genes"] == 3 and f.attrs["n_charts"] == 1
        assert str(f.attrs["description"]) == "# note"
        assert f["namespace/taxa"].shape == (4,)
        assert set(f["genes"].keys()) == {"0", "1", "2"}
        c = f["charts/0"]
        assert c["P"].shape == (3, 2)
        assert c.attrs["metric_w"] == tri.tree_metric.w
        g0 = c["genes/0"]
        assert g0["niche_ij"].shape == (1, 2)
        assert g0["logL"].shape == (1,)
        assert g0["tree"].shape == (1,)
        assert str(f["provenance"].attrs["author"]) == "ada"


def test_provenance_has_required_fields():
    p = survey_io._provenance(device="cpu", author=None)
    for k in ("author", "hostname", "os", "python_version", "numba_version",
              "cuda_version", "hifuku_version", "git_sha", "timestamp", "argv"):
        assert k in p and isinstance(p[k], str)
    assert p["cuda_version"] == "cpu"          # device="cpu"


def test_provenance_author_override():
    assert survey_io._provenance("cpu", "ada")["author"] == "ada"


def test_sha256_of_file(tmp_path):
    f = tmp_path / "a.txt"
    f.write_bytes(b"hello")
    import hashlib
    assert survey_io._sha256(f) == hashlib.sha256(b"hello").hexdigest()


def test_load_survey_round_trips_map_and_chart(tmp_path):
    tt, tri, r, results = _tiny_survey(tmp_path)
    out = tmp_path / "s.h5"
    save_survey(out, taxon_table=tt, triangle=tri,
                gene_labels=["gA", "gB", "gC"], alignment_paths=[None, None, None],
                results=results, model_label="jc69", device="cpu", seed=0,
                n_iters=100, description="# note", author="ada")

    s = load_survey(out)
    assert s.description == "# note"
    assert s.provenance["author"] == "ada"
    assert [g.label for g in s.genes] == ["gA", "gB", "gC"]
    assert len(s.charts) == 1
    chart = s.charts[0]
    # chart reconstructed with the same metric
    assert chart.triangle.tree_metric.w == tri.tree_metric.w
    np.testing.assert_allclose(chart.triangle.dist, tri.dist)
    arch = chart.archive("gA")
    assert isinstance(arch, EliteArchive)
    assert arch.n_filled == 1
    # elite map restored
    (key,) = list(arch.keys)
    assert abs(arch.elites[key].logL - (-100.0)) < 1e-9
    # lazy tree materializes and matches leaf count
    assert arch.tree_at(key).n_leaves == 4
    # the materialized elite tree round-trips exactly to the saved original
    gi = key[0]
    assert arch.tree_at(key).as_newick() == r[gi].as_newick()


def test_load_survey_frame(tmp_path):
    tt, tri, r, results = _tiny_survey(tmp_path)
    out = tmp_path / "s.h5"
    save_survey(out, taxon_table=tt, triangle=tri, gene_labels=["gA", "gB", "gC"],
                alignment_paths=[None, None, None], results=results,
                model_label="jc69", device="cpu", seed=0, n_iters=100)
    df = load_survey(out).frame()
    assert set(["gene", "chart", "i", "j", "lam1", "lam2", "logL", "z"]).issubset(df.columns)
    assert len(df) == 3          # one elite per gene
