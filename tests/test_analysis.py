from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from hifuku import analysis
from tests.scheduling import copy_of, shared_folder

@pytest.fixture
def run_dir(tmp_path_factory, tmp_path):
    """Three survey files of two chained legs each, named as the move-mix
    runs name theirs, and one leg that the QD-score rule halts.

    The three files are copies of one survey: the load tests read only the
    file names, and the chain test reads one file.  The surveys run once per
    suite run.  Each test gets its own copy."""
    import shutil

    from hifuku.framework import Framework
    from tests.conftest import four_taxon_spec
    from tests.small_surveys import HALTING, sealed_legs

    def build(shared):
        (shared / "alignments").mkdir()
        spec = four_taxon_spec(shared / "alignments")
        framework = Framework.build(spec)
        (shared / "run").mkdir()
        first, *others = ("gA__m0-s0", "gA__m0-s1", "gA__m1-s0")
        sealed_legs(spec, framework, shared / "run" / f"{first}.h5", 2,
                    prefix="gA-L")
        for name in others:
            shutil.copy2(shared / "run" / f"{first}.h5", shared / "run" / f"{name}.h5")
        (shared / "halted").mkdir()
        sealed_legs(spec, framework, shared / "halted" / "halted.h5", 1, params=HALTING)

    shared = shared_folder(tmp_path_factory, "test_analysis-run_dir", build)
    copy = copy_of(shared, tmp_path / "surveys")
    return copy / "run", copy / "halted" / "halted.h5"


def test_load_takes_files_directories_globs_and_mixtures(run_dir):
    run_dir, _halted = run_dir
    files = sorted(run_dir.glob("*.h5"))
    by_dir = analysis.load(run_dir)
    by_glob = analysis.load(str(run_dir / "*m0*.h5"))
    mixed = analysis.load(files[0], str(run_dir / "*m1*.h5"))
    assert set(by_dir) == set(files)
    assert all("m0" in p.name for p in by_glob)
    assert files[0] in mixed and len(mixed) > 1


def test_load_refuses_a_path_that_matches_nothing(tmp_path):
    with pytest.raises(FileNotFoundError):
        analysis.load(tmp_path / "missing.h5")


def test_run_chain_follows_parent_links_not_labels(run_dir):
    run_dir, _halted = run_dir
    survey = analysis.load(sorted(run_dir.glob("*.h5"))[0]).popitem()[1]
    chain = analysis.run_chain(survey)
    assert len(chain) > 1
    for parent, child in zip(chain, chain[1:]):
        assert child.surveys[0].parent == parent.run_id


def test_qd_history_rises_and_beta_is_nan_where_undecided(run_dir):
    """A leg that runs past the guard of the QD-score rule has a decided growth
    exponent at its end, and none at its start."""
    _folder, halted = run_dir
    survey = analysis.load(halted).popitem()[1]
    v, q, beta = analysis.qd_history(survey)
    assert np.all(np.diff(q) >= -1e-9)
    assert np.isnan(beta[0])
    assert np.isfinite(beta[-1])


def test_the_hypsometric_curve_is_best_first():
    arch = SimpleNamespace(elites={(0, 0): SimpleNamespace(logL=-3.0),
                                   (0, 1): SimpleNamespace(logL=-1.0)})
    assert list(analysis.hypsometric_curve(arch)) == [-1.0, -3.0]


def test_explored_edge_traces_a_square_and_fills_its_hole():
    anchors = SimpleNamespace(P1=np.array([1.0, 0.0]), P2=np.array([0.0, 1.0]),
                              P3=np.array([0.0, 0.0]))
    elites = {(i, j): SimpleNamespace(logL=0.0)
              for i in range(3) for j in range(3) if (i, j) != (1, 1)}
    arch = SimpleNamespace(elites=elites, origin=0.0, cell=0.1)
    lines = analysis.explored_edge(arch, anchors)
    assert len(lines) == 1
    x, y = lines[0]
    # The outline runs along the cell edges of a 3 by 3 block, 0.3 wide.
    assert np.isclose(x.min(), 0.0) and np.isclose(x.max(), 0.3)
    assert np.isclose(y.min(), 0.0) and np.isclose(y.max(), 0.3)
    assert np.isclose(x[0], x[-1]) and np.isclose(y[0], y[-1])
    # The empty middle niche is filled, so no line passes near it.
    assert np.hypot(x - 0.15, y - 0.15).min() > 0.1


def _rec(parent, qd=None, history=None, elites=None, gene="g", chart=0):
    # No snapshot: a record without one must still give its history.
    return SimpleNamespace(
        parent=parent, qd=qd, history=history, gene=gene, chart=chart,
        archive=SimpleNamespace(elites={
            k: SimpleNamespace(logL=v) for k, v in (elites or {}).items()}))


def _run(run_id, parent, qd=None, history=None, elites=None, records=None):
    if records is None:
        records = [_rec(parent, qd, history, elites)]
    return SimpleNamespace(run_id=run_id, surveys=records, label=run_id)


def _survey(*runs):
    return SimpleNamespace(
        runs=list(runs),
        run_by_label=lambda label: next(r for r in runs if r.label == label))


def test_qd_history_reads_the_rows_of_a_record_with_fewer_rows_than_history():
    history = np.zeros((6, 5))
    history[:, 0] = [0, 1000, 2000, 4000, 8000, 16000]
    # The record continues a parent with no rows, so it holds four rows.
    sums = np.array([10.0, 20.0, 40.0, 80.0])
    counts = np.array([2.0, 3.0, 4.0, 5.0])
    minima = np.array([-3.0, -3.0, -3.0, -2.0])
    qd = np.column_stack([sums, counts, minima])
    survey = _survey(_run("a", "ab initio", qd=qd, history=history))
    v, q, beta = analysis.qd_history(survey)
    assert np.array_equal(v, [2000, 4000, 8000, 16000])
    assert np.allclose(q, sums - counts * -2.0)
    # The guard is two doublings past the first positive variation count.
    assert np.all(np.isnan(beta[:2])) and np.all(np.isfinite(beta[2:]))


def test_qd_history_treats_an_empty_qd_array_as_absent():
    elites = {(0, 0): -1.0, (0, 1): -3.0}
    history = np.zeros((2, 5))
    history[:, 0] = [0, 1000]
    survey = _survey(_run("a", "ab initio", qd=np.zeros((0, 3)),
                          history=history, elites=elites))
    v, q, beta = analysis.qd_history(survey)
    assert list(v) == [1000.0] and list(q) == [2.0]
    assert np.isnan(beta[0])


def _two_gene_survey(qd=True):
    """One run that holds the records of two genes with different rows."""
    history = np.zeros((5, 5))
    history[:, 0] = [0, 100, 200, 400, 800]
    records = []
    for gene, scale in (("alpha", 1.0), ("beta", 3.0)):
        rows = np.column_stack([scale * np.arange(1.0, 6.0), np.ones(5),
                                np.zeros(5)])
        records.append(_rec("ab initio", qd=rows if qd else np.zeros((0, 3)),
                            history=history, gene=gene,
                            elites={(0, 0): 0.0, (0, 1): -scale}))
    return _survey(_run("a", "ab initio", records=records))


@pytest.mark.parametrize("qd", [True, False])
def test_qd_history_of_a_run_with_two_genes_needs_a_gene(qd):
    with pytest.raises(ValueError, match="alpha.*beta"):
        analysis.qd_history(_two_gene_survey(qd))


def test_qd_history_gives_the_rows_of_the_gene_it_names():
    survey = _two_gene_survey()
    for gene, scale in (("alpha", 1.0), ("beta", 3.0)):
        v, q, _ = analysis.qd_history(survey, gene=gene)
        assert np.array_equal(v, [0, 100, 200, 400, 800])
        assert np.allclose(q, scale * np.arange(1.0, 6.0))


def test_the_fallback_of_qd_history_reads_the_gene_it_names():
    survey = _two_gene_survey(qd=False)
    for gene, scale in (("alpha", 1.0), ("beta", 3.0)):
        v, q, _ = analysis.qd_history(survey, gene=gene)
        assert list(v) == [800.0] and list(q) == [scale]


def test_run_chain_follows_the_parent_of_the_gene_it_names():
    old = _run("a", "ab initio", records=[_rec("ab initio", gene="alpha")])
    new = _run("b", None, records=[_rec("a", gene="alpha"),
                                   _rec("ab initio", gene="beta")])
    survey = _survey(old, new)
    assert [r.run_id for r in analysis.run_chain(survey, gene="alpha")] == [
        "a", "b"]
    assert [r.run_id for r in analysis.run_chain(survey, gene="beta")] == [
        "b"]
    with pytest.raises(ValueError, match="name the gene"):
        analysis.run_chain(survey)


def _no_read(monkeypatch):
    monkeypatch.setattr(analysis, "Survey", SimpleNamespace(load=lambda p: p))


def test_load_refuses_an_empty_directory(tmp_path):
    with pytest.raises(FileNotFoundError):
        analysis.load(tmp_path)


def test_load_gives_one_entry_for_two_spellings_of_one_file(
        tmp_path, monkeypatch):
    _no_read(monkeypatch)
    (tmp_path / "a.h5").write_bytes(b"")
    monkeypatch.chdir(tmp_path)
    found = analysis.load("a.h5", tmp_path / "a.h5", str(tmp_path / "*.h5"))
    assert list(found) == [Path("a.h5")]


def test_a_pattern_gives_only_survey_files(tmp_path, monkeypatch):
    _no_read(monkeypatch)
    (tmp_path / "a.h5").write_bytes(b"")
    (tmp_path / "a.txt").write_bytes(b"")
    assert list(analysis.load(str(tmp_path / "a.*"))) == [tmp_path / "a.h5"]
    with pytest.raises(FileNotFoundError):
        analysis.load(str(tmp_path / "*.txt"))


def test_run_chain_starts_at_the_earliest_run_present_when_a_parent_is_missing():
    survey = _survey(_run("b", "gone"), _run("c", "b"))
    assert [r.run_id for r in analysis.run_chain(survey)] == ["b", "c"]


def test_run_chain_stops_on_a_cycle_given_an_explicit_label():
    survey = _survey(_run("a", "b"), _run("b", "a"))
    assert {r.run_id for r in analysis.run_chain(survey, "a")} == {"a", "b"}


def test_explored_edge_of_an_empty_archive_is_an_empty_list():
    arch = SimpleNamespace(elites={}, origin=0.0, cell=0.1)
    assert analysis.explored_edge(arch, None) == []


# ---- per-tree Kishino-Hasegawa scale -----------------------------------

_KH_ALN = """>A
AACGTTACGA
>B
AACGTAACGA
>C
AGCGTAATGA
>D
GACGTAATGG
"""
_KH_TREES = {
    (0, 0): "((A:0.1,B:0.2):0.05,(C:0.15,D:0.1):0.05)",
    (0, 1): "((A:0.1,C:0.2):0.05,(B:0.15,D:0.1):0.05)",
    (1, 0): "((A:0.1,D:0.2):0.05,(B:0.15,C:0.1):0.05)",
    (1, 1): "((A:0.3,B:0.2):0.05,(C:0.15,D:0.4):0.05)",
}


class _Archive:
    """The two members of an archive that the scale reads."""

    def __init__(self, trees):
        self._trees = trees
        self.keys = list(trees)

    def tree_at(self, key):
        return self._trees[key]


def _kh_fixture(tmp_path, keys=None):
    from hifuku.alignment import load_alignment
    from hifuku.substitution import jc69
    from hifuku.taxa import TaxonTable
    from hifuku.tree_io import read_tree
    tt = TaxonTable()
    trees = {k: read_tree(s, tt, from_string=True)
             for k, s in _KH_TREES.items() if keys is None or k in keys}
    path = tmp_path / "kh.fa"
    path.write_text(_KH_ALN)
    return _Archive(trees), load_alignment(str(path), tt), jc69()


def test_kh_scale_standard_errors_match_the_expanded_sites(tmp_path):
    from hifuku.analysis import kh_scale
    from hifuku.pruning import pattern_log_likelihoods
    archive, aln, model = _kh_fixture(tmp_path)
    scale = kh_scale(archive, aln, model)
    w = aln.weights.astype(int)
    per = {k: np.repeat(pattern_log_likelihoods(archive.tree_at(k), aln,
                                                model), w)
           for k in archive.keys}
    best = per[scale.best_key]
    for i, k in enumerate(archive.keys):
        d = best - per[k]
        n = d.size
        se = np.sqrt(n / (n - 1) * np.sum((d - d.mean()) ** 2))
        assert scale.se[i] == pytest.approx(se, rel=1e-12, abs=1e-12)
        assert scale.height[i] == pytest.approx(d.sum(), rel=1e-12,
                                                abs=1e-12)


def test_kh_scale_puts_the_best_tree_at_zero_and_aligns_with_keys(tmp_path):
    from hifuku.analysis import kh_scale
    archive, aln, model = _kh_fixture(tmp_path)
    scale = kh_scale(archive, aln, model)
    assert [tuple(k) for k in scale.keys] == archive.keys
    b = archive.keys.index(scale.best_key)
    assert scale.height[b] == 0.0 and scale.z[b] == 0.0
    assert np.all(scale.height >= 0.0) and np.all(scale.z >= 0.0)
    assert scale.n_sites == 10


def test_kh_scale_of_one_elite(tmp_path):
    from hifuku.analysis import kh_scale
    archive, aln, model = _kh_fixture(tmp_path, keys={(0, 0)})
    scale = kh_scale(archive, aln, model)
    assert scale.z.tolist() == [0.0] and scale.best_key == (0, 0)


# ---- shorelines -----------------------------------------------------------

def _scale(cells, heights=None, se=1.0):
    """A KhScale over ``cells`` (key -> z), with ``se`` for every tree."""
    from hifuku.analysis import KhScale
    keys = list(cells)
    z = np.array([cells[k] for k in keys], float)
    h = z * se if heights is None else np.array([heights[k] for k in keys])
    best = keys[int(np.argmin(z))]
    return KhScale(keys=np.array(keys).reshape(-1, 2), height=h,
                   se=np.full(len(keys), se), z=z, n_sites=100,
                   best_key=best)


def test_the_shoreline_is_the_lowest_edge_z_with_holes_as_edge():
    from hifuku.analysis import shoreline
    # A 7 x 7 block with (3, 3) empty: a hole.  The border cells are high;
    # the eight neighbors of the hole are edge; (2, 3), beside the hole, is
    # the lowest edge cell.  The best cell (1, 5) touches neither the
    # outside nor the hole, so it is not edge.
    cells = {}
    for i in range(7):
        for j in range(7):
            if (i, j) == (3, 3):
                continue
            border = i in (0, 6) or j in (0, 6)
            cells[(i, j)] = 5.0 if border else 0.5
    cells[(2, 3)] = 0.2
    cells[(1, 5)] = 0.0
    s = shoreline(_scale(cells))
    assert s.edge_key == (2, 3) and s.edge_z == pytest.approx(0.2)
    assert s.n_edge == 24 + 8


def test_the_gate_z_needs_enough_trees_near_the_gate():
    from hifuku.analysis import shoreline
    from hifuku.constants import SHORELINE_GATE_MIN_ELITES
    k = SHORELINE_GATE_MIN_ELITES
    cells = {(0, j): float(j) for j in range(40)}
    heights = {(0, j): 10.0 if j < k else 99.0 for j in range(40)}
    s = shoreline(_scale(cells, heights), gate_height=10.0)
    assert s.gate_z == pytest.approx(np.median(np.arange(k)))
    heights = {(0, j): 10.0 if j < k - 1 else 99.0 for j in range(40)}
    assert shoreline(_scale(cells, heights), gate_height=10.0).gate_z is None
    assert shoreline(_scale(cells, heights)).gate_z is None


def test_an_archive_of_one_elite_has_no_shoreline():
    from hifuku.analysis import shoreline
    assert shoreline(_scale({(0, 0): 0.0})) is None


# ---- datum range ----------------------------------------------------------

def _shore(edge_z, gate_z=None):
    from hifuku.analysis import Shoreline
    return Shoreline(edge_z=edge_z, edge_key=(0, 0), gate_z=gate_z, n_edge=1)


def test_the_datum_range_takes_its_cap_from_the_lowest_edge():
    from hifuku.analysis import datum_range
    r = datum_range({"a": _shore(2.9), "b": _shore(1.22), "c": _shore(3.7)})
    assert r.cap == 1.22 and r.constraining == ("b",)
    assert r.default == 1.0
    assert r.per_gene == {"a": 2.9, "b": 1.22, "c": 3.7}


def test_the_default_is_the_largest_level_below_the_cap():
    from hifuku.analysis import datum_range
    assert datum_range({"a": _shore(1.7)}).default == 1.645
    assert datum_range({"a": _shore(2.5)}).default == 1.96
    assert datum_range({"a": _shore(0.8)}).default is None
    assert datum_range({"a": _shore(1.0)}).default is None


def test_tied_genes_both_constrain():
    from hifuku.analysis import datum_range
    r = datum_range({"b": _shore(1.5), "a": _shore(1.5), "c": _shore(2.0)})
    assert r.constraining == ("a", "b")


def test_the_datum_range_refuses_an_empty_study_and_a_missing_shoreline():
    from hifuku.analysis import datum_range
    with pytest.raises(ValueError):
        datum_range({})
    with pytest.raises(ValueError, match="b"):
        datum_range({"a": _shore(1.5), "b": None})


def _status_record(*, halt_rule="qd_score", halted=False, halt_iter=-1,
                   betas=(0.6, 0.6, 0.6, 0.6, 0.5, 0.45, 0.4),
                   with_qd=True):
    from hifuku.params import ArchiveParams
    params = dict(ArchiveParams(halt_rule=halt_rule).__dict__)
    v = [100.0 * 2 ** k for k in range(len(betas) + 1)]
    q = [1000.0]
    for b in betas:
        q.append(q[-1] * 2.0 ** b)
    history = np.array([(x, 1, 0.0, 0.0, 0.0) for x in v])
    qd = np.array([(s, 1.0, 0.0) for s in q]) if with_qd else None
    return SimpleNamespace(params=params, history=history, qd=qd, halted=halted,
                           halt_iter=halt_iter)


def test_halt_status_of_a_survey_still_growing():
    from hifuku.analysis import halt_status
    s = halt_status(_status_record())
    assert s.rule == "qd_score" and not s.halted and s.halted_at is None
    assert s.variations == 12800 and s.beta == pytest.approx(0.4)
    assert s.tau == 0.25 and s.projections
    assert all(t > 12800 for t in s.projections.values())


def test_halt_status_of_a_halted_survey_has_no_projections():
    from hifuku.analysis import halt_status
    s = halt_status(_status_record(halted=True, halt_iter=12800))
    assert s.halted and s.halted_at == 12800 and s.projections == {}


def test_halt_status_under_the_rate_rule():
    from hifuku.analysis import halt_status
    s = halt_status(_status_record(halt_rule="rate", with_qd=False))
    assert s.rule == "rate" and s.beta is None and s.tau is None
    assert s.projections == {}


def test_halt_status_without_qd_rows():
    from hifuku.analysis import halt_status
    s = halt_status(_status_record(with_qd=False))
    assert s.rule == "qd_score" and s.beta is None and s.projections == {}


def test_halt_status_projects_under_the_persistence_clause():
    from hifuku.analysis import halt_status
    from hifuku.halt import projected_totals, qd_scores
    rec = _status_record()
    s = halt_status(rec)
    rows = np.asarray(rec.qd, float)
    v = rec.history[:, 0]
    qd = qd_scores(rows[:, 0], rows[:, 1], rows[-1, 2])
    double, _ = projected_totals(v, qd, s.beta, 0.25, persist=True)
    assert s.projections and s.projections == pytest.approx(double)


def test_the_datum_range_table():
    from hifuku.analysis import datum_range
    frame = datum_range({"a": _shore(2.9, 4.1), "b": _shore(1.2)}).to_frame()
    assert frame.columns == ["gene", "edge_z", "gate_z", "constraining"]
    assert frame["gene"].to_list() == ["b", "a"]
    assert frame["constraining"].to_list() == [True, False]
    assert frame["gate_z"].to_list() == [None, 4.1]
