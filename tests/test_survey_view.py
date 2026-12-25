"""SurveyView on a live run and on a stored survey, without a browser."""
import importlib
import sys
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("anywidget")

from hifuku.digest import AB_INITIO  # noqa: E402
from hifuku.widgets import SurveyView  # noqa: E402

from tests.fixture_inputs import STORED_BRANCH_SCORE_SURVEY  # noqa: E402
from tests.tolerances import two_readings  # noqa: E402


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
    assert view.tree.entry("1,2")["newick"] == "(x1:1,y:1,z:2);"
    assert "-4.00" in view.tree.entry("1,2")["caption"]


def test_a_tree_request_before_the_run_ends_says_so():
    run = SimpleNamespace(framework=_framework(), record=lambda chart, gene: None)
    view = SurveyView(run, gene="g", chart=0)
    view.tree.requested = "1,2"
    assert view.tree.entry("1,2")["newick"] == ""
    assert "after the run" in view.tree.entry("1,2")["caption"]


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
    assert view.tree.entry("0,0")["newick"] == "(x0:1,y:1,z:0);"


def test_a_survey_with_no_record_of_the_gene_raises():
    survey = SimpleNamespace(framework=_framework(), records=lambda: [])
    with pytest.raises(KeyError, match="no survey of 'g' on chart 0"):
        SurveyView(survey, gene="g", chart=0)


def test_two_views_get_different_groups():
    run = SimpleNamespace(framework=_framework(), record=lambda chart, gene: None)
    a, b = SurveyView(run, gene="g"), SurveyView(run, gene="g")
    assert a.chart.group != b.chart.group
    assert a.chart.group == a.trace.group == a.tree.group


def _live(record=None):
    run = SimpleNamespace(framework=_framework(), record=lambda chart, gene: record)
    view = SurveyView(run, gene="g", chart=0)
    sent = []
    view.trace.send = lambda content, buffers=None: sent.append(content)
    return view, sent


def _checkpoint(view, task, iters, cells, final=False, cell=0.1):
    ij = np.array(list(cells), dtype=np.int64).reshape(-1, 2)
    view(task=task, iters=iters, elite_ij=ij, elite_logL=np.array(list(cells.values()), dtype=float),
         grid=(0.0, cell), final=final)


def test_group_names_are_unique_across_kernels():
    view, _ = _live()
    suffix = view.chart.group.rsplit("-", 1)[-1]
    assert len(suffix) == 32 and int(suffix, 16) >= 0


def test_the_live_view_ignores_other_genes_and_charts():
    view, _ = _live()
    mine = SimpleNamespace(chart=0, gene="g")
    _checkpoint(view, mine, 100, {(1, 2): -5.0})
    _checkpoint(view, SimpleNamespace(chart=0, gene="other"), 100, {(3, 3): -1.0, (4, 4): -2.0})
    _checkpoint(view, SimpleNamespace(chart=1, gene="g"), 100, {(3, 3): -1.0})
    assert np.frombuffer(view.chart.values, dtype="<f4").tolist() == [-5.0]


def test_a_new_task_of_the_gene_starts_the_view_again():
    view, _ = _live()
    first, second = SimpleNamespace(chart=0, gene="g"), SimpleNamespace(chart=0, gene="g")
    _checkpoint(view, first, 100, {(1, 2): -5.0}, final=True, cell=0.1)
    view.tree.add("1,2", "(a:1,b:1,c:1);")
    _checkpoint(view, second, 50, {(0, 0): -7.0}, final=True, cell=0.2)
    assert view.chart.geometry["cell"] == 0.2
    assert set(view.trace.series) == {"0,0"}
    assert view.tree.entry("1,2") is None and view.tree.trees == {}


def test_only_new_or_changed_values_are_sent_and_the_final_checkpoint_closes_each_row():
    view, sent = _live()
    task = SimpleNamespace(chart=0, gene="g")
    _checkpoint(view, task, 100, {(1, 2): -5.0, (0, 0): -9.0})
    _checkpoint(view, task, 200, {(1, 2): -5.0, (0, 0): -8.0})
    _checkpoint(view, task, 300, {(1, 2): -5.0, (0, 0): -8.0}, final=True)
    points = [p for m in sent for p in m["points"]]
    assert ["1,2", 200, -5.0] not in points
    assert ["0,0", 200, -8.0] in points
    assert view.trace.series["1,2"] == {"x": [100, 300], "y": [-5.0, -5.0]}
    assert view.trace.series["0,0"] == {"x": [100, 200, 300], "y": [-9.0, -8.0, -8.0]}


def test_a_stored_survey_sends_no_messages(monkeypatch):
    from hifuku.widgets.generic import Trace
    history = np.array([[100, 1, -9.0, 0.1, 0.1]])
    rec = SimpleNamespace(gene="g", chart=0, parent=AB_INITIO, history=history,
                          archive=_archive({(1, 2): -9.0}))
    survey = SimpleNamespace(framework=_framework(),
                             records=lambda: [(SimpleNamespace(run_id="r", label="r"), rec)])
    sent = []
    monkeypatch.setattr(Trace, "send", lambda self, content, buffers=None: sent.append(content))
    view = SurveyView(survey, gene="g")
    assert view.trace.series["1,2"] == {"x": [100], "y": [-9.0]}
    assert sent == []


def test_a_replicate_is_chosen_by_run_and_the_error_names_the_runs():
    history = np.array([[100, 1, -9.0, 0.1, 0.1]])
    a = SimpleNamespace(gene="g", chart=0, parent=AB_INITIO, history=history, archive=_archive({(1, 1): -3.0}))
    b = SimpleNamespace(gene="g", chart=0, parent=AB_INITIO, history=history, archive=_archive({(2, 2): -4.0}))
    runs = [SimpleNamespace(run_id="id-a", label="rep-a"), SimpleNamespace(run_id="id-b", label="rep-b")]
    survey = SimpleNamespace(framework=_framework(), records=lambda: [(runs[0], a), (runs[1], b)])
    with pytest.raises(ValueError, match="rep-a.*rep-b"):
        SurveyView(survey, gene="g")
    view = SurveyView(survey, gene="g", run="rep-b")
    assert np.frombuffer(view.chart.values, dtype="<f4").tolist() == [-4.0]
    assert SurveyView(survey, gene="g", run="id-a").trace.series["1,1"]["y"] == [-3.0]


def test_after_an_answer_the_request_is_cleared_so_the_key_can_be_asked_again():
    record = SimpleNamespace(archive=_archive({(1, 2): -4.0}))
    view, _ = _live(record)
    sent = []
    view.tree.send = lambda content, buffers=None: sent.append(content)
    view.tree.requested = "1,2"
    assert view.tree.requested is None
    view.tree.requested = "1,2"
    assert [m["key"] for m in sent] == ["1,2", "1,2"]


def test_the_view_displays_itself_as_the_last_expression_of_a_cell():
    view, _ = _live()
    assert hasattr(view, "_display_") and hasattr(view, "_ipython_display_")
    assert type(view._display_()).__name__ in ("HBox", "Html")


def test_the_chart_shows_the_triangle_before_the_first_checkpoint():
    view, _ = _live()
    geometry = view.chart.geometry
    assert geometry["vertices"] == [[0.0, 0.0], [1.0, 0.0], [0.5, 0.8]]
    assert geometry["labels"] == ["a", "b", "c"]
    assert geometry["cell"] is None


def test_a_view_shown_again_during_a_run_holds_every_point_and_tree():
    record = SimpleNamespace(archive=_archive({(1, 2): -4.0}))
    view, _ = _live(record)
    view.tree.send = lambda content, buffers=None: None
    task = SimpleNamespace(chart=0, gene="g")
    _checkpoint(view, task, 100, {(1, 2): -5.0})
    view.tree.requested = "1,2"
    assert view.trace.series == {} and view.tree.trees == {}
    view._display_()
    assert view.trace.series["1,2"] == {"x": [100], "y": [-5.0]}
    assert "1,2" in view.tree.trees
    _checkpoint(view, task, 200, {(1, 2): -4.0})
    view.sync()
    assert view.trace.series["1,2"]["y"] == [-5.0, -4.0]


def test_a_record_with_no_checkpoint_adds_no_trace_point():
    empty = np.zeros((0, 5))
    rec = SimpleNamespace(gene="g", chart=0, parent=AB_INITIO, history=empty,
                          archive=_archive({}))
    survey = SimpleNamespace(framework=_framework(),
                             records=lambda: [(SimpleNamespace(run_id="r", label="r"), rec)])
    view = SurveyView(survey, gene="g")
    assert view.trace.series["best log-likelihood"] == {"x": [], "y": [],
                                                        "title": "best log-likelihood"}
    assert len(view.chart.values) == 0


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
    live.tree.send = lambda content, buffers=None: None
    live.tree.requested = key
    assert live.tree.entry(key)["newick"].endswith(";")

    stored = SurveyView(Survey(framework=framework, runs=[run.finish()]), gene="gA", chart=0)
    assert len(np.frombuffer(stored.chart.values, dtype="<f4")) == n
    assert len(stored.trace.series["best log-likelihood"]["x"]) == len(record.history)


def test_the_mst_option_draws_a_spanning_tree_of_the_elites(synthetic_spec, framework):
    """n elites give n - 1 links between filled cells, at the elites' places."""
    from hifuku.batch import Batch, WorkSpec
    from hifuku.survey_io import Survey, SurveyRun

    batch = Batch(framework=synthetic_spec, label="one",
                  work=[WorkSpec(chart=0, genes=["gA"])],
                  params=dict(cell=0.05, seed=0, force_full_run=True,
                              logl_margin=50.0, n_iters=1000))
    run = SurveyRun.prepare(batch, framework, device="cpu")
    record = run.execute(run.tasks[0], monitor=False)
    view = SurveyView(Survey(framework=framework, runs=[run.finish()]), gene="gA", chart=0,
                      mst=True)
    n = len(record.archive.elites)
    links = np.frombuffer(view.chart.links, dtype="<i4").reshape(-1, 2, 2)
    assert len(links) == n - 1
    filled = {tuple(k) for k in record.archive.elites}
    assert all(tuple(end) in filled for link in links for end in link)
    # The links join every elite into one tree.
    joined = {tuple(links[0, 0])}
    for _ in range(n):
        joined |= {tuple(e) for link in links if {tuple(link[0]), tuple(link[1])} & joined
                   for e in link}
    assert joined == filled
    assert view.chart.links_label == "Minimum spanning tree"
    assert len(np.frombuffer(view.chart.places, dtype="<f4")) == 2 * n
    # No spanning tree is shorter on the chart than the chart's own minimum.
    assert view.mst_extension >= 1.0 - 1e-12


@pytest.mark.platform_pins
def test_the_branch_score_extension_factor_is_the_pinned_value(synthetic_spec, framework):
    """The branch-score path of show_mst keeps the factor it gave when it was
    first written."""
    from hifuku.batch import Batch, WorkSpec
    from hifuku.survey_io import Survey, SurveyRun

    batch = Batch(framework=synthetic_spec, label="one",
                  work=[WorkSpec(chart=0, genes=["gA"])],
                  params=dict(cell=0.05, seed=0, force_full_run=True,
                              logl_margin=50.0, n_iters=1000))
    run = SurveyRun.prepare(batch, framework, device="cpu")
    run.execute(run.tasks[0], monitor=False)
    view = SurveyView(Survey(framework=framework, runs=[run.finish()]), gene="gA", chart=0)
    assert view.show_mst() == pytest.approx(PINNED_BRANCH_SCORE_EXTENSION, rel=1e-6)


#: The extension factor that test_the_branch_score_extension_factor_is_the_pinned_value
#: measures on the synthetic survey, as computed before the quartet path existed.
#: Linux only: on macOS the CPU walk takes another path (libm rounds exp and
#: log differently), and the factor is 2.3965002235641477.
PINNED_BRANCH_SCORE_EXTENSION = 2.554209223887062

#: The extension factor of the stored branch-score survey STORED_BRANCH_SCORE_SURVEY.
STORED_BRANCH_SCORE_EXTENSION = 1.6519897743115879


def _swap_gap(D, edges):
    """The smallest amount by which an edge outside the spanning tree
    ``edges`` is longer than the longest edge of the tree path that it
    closes.  If every distance moves by less than half of it, the tree stays
    the one minimum spanning tree (the cycle property)."""
    n = D.shape[0]
    neighbors = {i: [] for i in range(n)}
    for a, b in edges:
        neighbors[int(a)].append(int(b))
        neighbors[int(b)].append(int(a))
    gap = np.inf
    for start in range(n):
        longest = np.full(n, -1.0)
        longest[start] = 0.0
        stack = [start]
        while stack:
            here = stack.pop()
            for there in neighbors[here]:
                if longest[there] < 0.0:
                    longest[there] = max(longest[here], D[here, there])
                    stack.append(there)
        for end in range(start + 1, n):
            if end not in neighbors[start]:
                gap = min(gap, D[start, end] - longest[end])
    return gap


@pytest.mark.skipif(not STORED_BRANCH_SCORE_SURVEY.is_file(),
                    reason="the shipped survey file is absent")
def test_the_branch_score_extension_factor_of_a_stored_survey_is_the_pinned_value():
    """The branch-score path of show_mst keeps its factor on a stored survey,
    on any platform.

    The file holds the trees and places of the elites, so no walk runs.  The
    split coordinates select the edges of the minimum spanning tree.  The
    test makes sure that the tree is unique: each edge swap is longer by
    more than twice the change of a distance that a reading can cause.  The
    factor is then the ratio of two tree lengths on the chart positions.
    These come from stored places through correctly rounded operations in a
    fixed order, so they are the same on every platform.  The tolerance is
    twice the bound of one reading of that ratio.

    Derived in
    docs/theory/algebra/higham2002accuracy-venna2001neighborhood-record-measure-rounding.py,
    sections 3, 8 and 9.
    Ref: higham2002accuracy; smith2022robust (the extension factor).
    """
    from hifuku.fidelity import minimum_spanning_tree, minimum_spanning_tree_of_distances
    from hifuku.ordination import split_coordinates
    from hifuku.precision import (coordinate_distance_error, ratio_error,
                                  split_coordinate_error, tree_length_error)
    from hifuku.survey_io import Survey

    survey = Survey.load(STORED_BRANCH_SCORE_SURVEY, verify=False)
    view = SurveyView(survey, gene="geneB", chart=0)
    archive = view._record().archive
    V = split_coordinates([archive.tree_at(key) for key in archive.elites], survey.metric)
    x, y, _logL, _z = archive.points(coords="cartesian")
    X = np.column_stack([x, y])
    diff = V[:, None, :] - V[None, :, :]
    D = np.sqrt(np.einsum("ijk,ijk->ij", diff, diff))
    edges = minimum_spanning_tree_of_distances(D)
    tree_error = coordinate_distance_error(V, split_coordinate_error(V.shape[1] // 2))
    assert _swap_gap(D, edges) > 4 * tree_error

    def length(tree_edges):
        return float(np.linalg.norm(X[tree_edges[:, 0]] - X[tree_edges[:, 1]], axis=1).sum())

    chart_error = coordinate_distance_error(X)
    on_chart, own = length(edges), length(minimum_spanning_tree(X))
    n_edges = len(edges)
    bound = ratio_error(on_chart, tree_length_error(n_edges, chart_error, on_chart),
                        own, tree_length_error(n_edges, chart_error, own))
    assert abs(view.show_mst() - STORED_BRANCH_SCORE_EXTENSION) <= two_readings(bound)


def test_without_the_extra_the_import_names_it(monkeypatch):
    monkeypatch.setitem(sys.modules, "anywidget", None)
    for name in [n for n in sys.modules if n.startswith("hifuku.widgets")]:
        monkeypatch.delitem(sys.modules, name)
    with pytest.raises(ImportError, match=r"hifuku\[notebook\]"):
        importlib.import_module("hifuku.widgets")
