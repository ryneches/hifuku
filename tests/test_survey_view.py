"""SurveyView on a live run and on a stored survey, without a browser."""
import importlib
import sys
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("anywidget")

from hifuku.digest import AB_INITIO  # noqa: E402
from hifuku.widgets import SurveyView  # noqa: E402


def _framework():
    tri = SimpleNamespace(P1=np.array([0.0, 0.0]), P2=np.array([1.0, 0.0]), P3=np.array([0.5, 0.8]))
    return SimpleNamespace(charts=[SimpleNamespace(triangle=tri, anchors=("a", "b", "c"))])


def _archive(cells, cell=0.1, origin=0.0):
    elites = {k: SimpleNamespace(logL=v) for k, v in cells.items()}
    return SimpleNamespace(elites=elites, cell=cell, origin=origin,
                           newick_at=lambda key: f"(x{key[0]}:1,y:1,z:{key[1]});")


def test_a_live_view_shows_each_checkpoint_and_adds_trace_points():
    run = SimpleNamespace(framework=_framework(), record=lambda chart, gene: None)
    view = SurveyView(run, gene="g", chart=0)
    sent = []
    view.trace.send = lambda content, buffers=None: sent.append(content)
    view(iters=100, elite_ij=np.array([[1, 2]]), elite_logL=np.array([-5.0]),
         grid=(0.0, 0.1), final=False)
    view(iters=200, elite_ij=np.array([[1, 2], [0, 0]]), elite_logL=np.array([-4.0, -9.0]),
         grid=(0.0, 0.1), final=True)
    assert np.frombuffer(view.chart.values, dtype="<f4").tolist() == [-4.0, -9.0]
    assert view.chart.geometry["cell"] == 0.1
    assert view.chart.geometry["labels"] == ["a", "b", "c"]
    points = [p for m in sent for p in m["points"]]
    assert ["1,2", 100, -5.0] in points and ["0,0", 200, -9.0] in points
    assert view.trace.series["1,2"]["y"] == [-5.0, -4.0]     # synced on the final checkpoint


def test_a_tree_request_on_a_finished_live_run_is_answered_from_its_archive():
    record = SimpleNamespace(archive=_archive({(1, 2): -4.0}))
    run = SimpleNamespace(framework=_framework(),
                          record=lambda chart, gene: record if (chart, gene) == (0, "g") else None)
    view = SurveyView(run, gene="g", chart=0)
    view.tree.requested = "1,2"
    assert view.tree.trees["1,2"]["newick"] == "(x1:1,y:1,z:2);"
    assert "-4.00" in view.tree.trees["1,2"]["caption"]


def test_a_tree_request_before_the_run_ends_says_so():
    run = SimpleNamespace(framework=_framework(), record=lambda chart, gene: None)
    view = SurveyView(run, gene="g", chart=0)
    view.tree.requested = "1,2"
    assert view.tree.trees["1,2"]["newick"] == ""
    assert "after the run" in view.tree.trees["1,2"]["caption"]


def test_a_stored_chain_gives_one_point_per_segment_and_the_history_rows():
    history_1 = np.array([[100, 1, -9.0, 0.1, 0.1], [200, 1, -8.0, 0.1, 0.1]])
    history_2 = np.vstack([history_1, [[300, 2, -4.0, 0.1, 0.1]]])
    first = SimpleNamespace(gene="g", chart=0, parent=AB_INITIO, history=history_1,
                            archive=_archive({(1, 2): -8.0}))
    second = SimpleNamespace(gene="g", chart=0, parent="run-1", history=history_2,
                             archive=_archive({(1, 2): -6.0, (0, 0): -4.0}))
    runs = [SimpleNamespace(run_id="run-1"), SimpleNamespace(run_id="run-2")]
    survey = SimpleNamespace(framework=_framework(),
                             records=lambda: [(runs[0], first), (runs[1], second)])
    view = SurveyView(survey, gene="g", chart=0)
    assert view.trace.series["1,2"] == {"x": [200, 300], "y": [-8.0, -6.0]}
    assert view.trace.series["0,0"] == {"x": [300], "y": [-4.0]}
    best = view.trace.series["best log-likelihood"]
    assert best["x"] == [100, 200, 300] and best["y"] == [-9.0, -8.0, -4.0]
    assert view.trace.fallback == "best log-likelihood"
    assert sorted(np.frombuffer(view.chart.values, dtype="<f4").tolist()) == [-6.0, -4.0]
    view.tree.requested = "0,0"
    assert view.tree.trees["0,0"]["newick"] == "(x0:1,y:1,z:0);"


def test_a_survey_with_no_record_of_the_gene_raises():
    survey = SimpleNamespace(framework=_framework(), records=lambda: [])
    with pytest.raises(KeyError, match="no survey of 'g' on chart 0"):
        SurveyView(survey, gene="g", chart=0)


def test_two_views_get_different_groups():
    run = SimpleNamespace(framework=_framework(), record=lambda chart, gene: None)
    a, b = SurveyView(run, gene="g"), SurveyView(run, gene="g")
    assert a.chart.group != b.chart.group
    assert a.chart.group == a.trace.group == a.tree.group


def test_a_real_run_feeds_the_view_live_and_as_a_stored_survey(synthetic_spec, framework):
    from hifuku.batch import Batch, WorkSpec
    from hifuku.survey_io import Survey, SurveyRun

    batch = Batch(framework=synthetic_spec, label="one",
                  work=[WorkSpec(chart=0, genes=["gA"])],
                  params=dict(cell=0.05, seed=0, force_full_run=True,
                              logl_margin=50.0, n_iters=1000))
    run = SurveyRun.prepare(batch, framework, device="cpu")
    task = run.tasks[0]
    live = SurveyView(run, gene="gA", chart=0)
    live.trace.send = lambda content, buffers=None: None
    record = run.execute(task, monitor=live)
    n = len(record.archive.elites)
    assert len(np.frombuffer(live.chart.values, dtype="<f4")) == n
    key = next(iter(live.trace.series))
    live.tree.requested = key
    assert live.tree.trees[key]["newick"].endswith(";")

    stored = SurveyView(Survey(framework=framework, runs=[run.finish()]), gene="gA", chart=0)
    assert len(np.frombuffer(stored.chart.values, dtype="<f4")) == n
    assert len(stored.trace.series["best log-likelihood"]["x"]) == len(record.history)


def test_without_the_extra_the_import_names_it(monkeypatch):
    monkeypatch.setitem(sys.modules, "anywidget", None)
    for name in [n for n in sys.modules if n.startswith("hifuku.widgets")]:
        monkeypatch.delitem(sys.modules, name)
    with pytest.raises(ImportError, match=r"hifuku\[notebook\]"):
        importlib.import_module("hifuku.widgets")
