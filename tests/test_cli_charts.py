"""Tests for the chart-selection command and the one-step run.

``hifuku charts`` closes the loop between the specs: it writes exactly the
framework file and the batch file ``hifuku survey`` consumes, so the explicit
path is three commands and nothing is hidden between them.  ``hifuku run``
collapses the first two, and ``--save-plan`` keeps the selection a caller can
reproduce.

The two files are written together because chart selection produces both halves
at once: the anchors it chose, which are a coordinate system, and the gene it
put on each, which is work done inside one.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from hifuku.batch import Batch
from hifuku.cli import build_parser, main
from hifuku.framework import FrameworkSpec
from hifuku.params import SelectionParams
from hifuku.survey_io import Survey

from tests.fixture_inputs import SYNTHETIC_2D as _SYNTH  # noqa: E402
from tests.fixture_inputs import NCLDV_MARKERS  # noqa: E402

pytestmark = pytest.mark.skipif(not (_SYNTH / "geneA.fasta").exists(),
                                reason="synthetic dataset absent")

_ALNS = [str(_SYNTH / f"gene{g}.fasta") for g in ("A", "B", "C")]


def _sub(name):
    parser = build_parser()
    return parser._subparsers._group_actions[0].choices[name]


def _flags(name):
    return {opt for action in _sub(name)._actions for opt in action.option_strings}


# ---- the generated surface extends to selection ----------------------------

def test_every_selection_parameter_has_a_flag():
    """The same generation rule, so the third surface cannot drift either."""
    for command in ("charts", "run"):
        flags = _flags(command)
        for f in dataclasses.fields(SelectionParams):
            assert "--" + f.name.replace("_", "-") in flags, (command, f.name)


def test_run_also_takes_the_survey_parameters():
    from hifuku.params import ArchiveParams
    flags = _flags("run")
    for f in dataclasses.fields(ArchiveParams):
        assert "--" + f.name.replace("_", "-") in flags, f.name


def test_charts_does_not_take_the_survey_parameters():
    """charts runs no survey, so a survey flag there would do nothing."""
    flags = _flags("charts")
    assert "--n-iters" not in flags
    assert "--checkpoint-every" not in flags


# ---- charts writes a runnable pair of files ---------------------------------

def _batch_beside(framework_path):
    """The batch file ``hifuku charts`` writes beside its framework."""
    return framework_path.with_name(
        f"{framework_path.stem}-batch{framework_path.suffix}")


def test_charts_writes_a_framework_that_loads(tmp_path):
    out = tmp_path / "f.toml"
    main(["charts", *_ALNS, "--out", str(out), "--model", "jc69"])
    spec = FrameworkSpec.from_toml(out)       # validates its own labels
    assert spec.charts
    assert set(spec.alignments) == {"geneA", "geneB", "geneC"}


def test_charts_writes_a_batch_beside_it(tmp_path):
    out = tmp_path / "f.toml"
    main(["charts", *_ALNS, "--out", str(out), "--model", "jc69"])
    batch = Batch.from_toml(_batch_beside(out))
    assert batch.work
    # The batch names its framework by path, so a second batch can be written
    # later against the same coordinates.
    assert batch.framework == "f.toml"
    assert batch.resolve_framework() == FrameworkSpec.from_toml(out)


def test_the_written_files_need_no_edits(tmp_path):
    """The point of the loop: charts emits what survey consumes."""
    fpath = tmp_path / "f.toml"
    main(["charts", *_ALNS, "--out", str(fpath), "--model", "jc69"])
    out = tmp_path / "s.h5"
    main(["survey", str(_batch_beside(fpath)), str(out), "--device", "cpu",
          "--n-iters", "1500", "--cell", "0.2", "--no-halt"])
    assert Survey.load(out).charts


def test_every_gene_reaches_a_chart(tmp_path):
    out = tmp_path / "f.toml"
    main(["charts", *_ALNS, "--out", str(out), "--model", "jc69"])
    spec = FrameworkSpec.from_toml(out)
    batch = Batch.from_toml(_batch_beside(out))
    placed = {g for unit in batch.work for g in unit.genes}
    assert placed == set(spec.alignments)


def test_charts_reports_what_it_chose(tmp_path, capsys):
    out = tmp_path / "f.toml"
    main(["charts", *_ALNS, "--out", str(out), "--model", "jc69"])
    printed = capsys.readouterr().out
    assert "chart" in printed.lower()
    assert str(out) in printed
    assert str(_batch_beside(out)) in printed


def test_a_pool_of_two_alignments_exits(tmp_path, capsys):
    with pytest.raises(SystemExit):
        main(["charts", _ALNS[0], _ALNS[1], "--out", str(tmp_path / "p.toml")])
    assert "three" in capsys.readouterr().err


# ---- run collapses the two steps -------------------------------------------

def test_run_produces_a_survey(tmp_path):
    out = tmp_path / "s.h5"
    main(["run", *_ALNS, str(out), "--device", "cpu", "--model", "jc69",
          "--n-iters", "1500", "--cell", "0.2", "--no-halt"])
    survey = Survey.load(out)
    assert survey.charts
    assert survey.runs[0].surveys


def test_save_plan_records_the_selection(tmp_path):
    out = tmp_path / "s.h5"
    plan_path = tmp_path / "plan.toml"
    main(["run", *_ALNS, str(out), "--device", "cpu", "--model", "jc69",
          "--n-iters", "1500", "--cell", "0.2", "--no-halt",
          "--save-plan", str(plan_path)])
    assert plan_path.exists()
    assert FrameworkSpec.from_toml(plan_path).charts
    assert Batch.from_toml(_batch_beside(plan_path)).work


def test_the_saved_plan_reproduces_the_same_charts(tmp_path):
    """A run nobody can reconstruct is not a result."""
    first = tmp_path / "a.h5"
    plan_path = tmp_path / "plan.toml"
    main(["run", *_ALNS, str(first), "--device", "cpu", "--model", "jc69",
          "--n-iters", "1500", "--cell", "0.2", "--no-halt",
          "--save-plan", str(plan_path)])
    second = tmp_path / "b.h5"
    main(["survey", str(_batch_beside(plan_path)), str(second),
          "--device", "cpu"])

    a, b = Survey.load(first), Survey.load(second)
    assert [c.anchors for c in a.charts] == [c.anchors for c in b.charts]
    assert _placed(a) == _placed(b)
    # The charts are the same charts, not merely the same anchors.
    assert a.framework.digest() == b.framework.digest()


def _placed(survey):
    """Which gene ran on which chart, as a set."""
    return {(rec.chart, rec.gene) for _run, rec in survey.records()}


def test_run_equals_the_two_step_path(tmp_path):
    """With one seed, one command and two commands give the same archives."""
    one = tmp_path / "one.h5"
    main(["run", *_ALNS, str(one), "--device", "cpu", "--model", "jc69",
          "--n-iters", "1500", "--cell", "0.2", "--seed", "0",
          "--no-halt"])

    plan_path = tmp_path / "plan.toml"
    main(["charts", *_ALNS, "--out", str(plan_path), "--model", "jc69"])
    two = tmp_path / "two.h5"
    main(["survey", str(_batch_beside(plan_path)), str(two), "--device", "cpu",
          "--n-iters", "1500", "--cell", "0.2", "--seed", "0",
          "--no-halt"])

    a, b = Survey.load(one), Survey.load(two)
    assert a.framework.digest() == b.framework.digest()
    assert _placed(a) == _placed(b)
    for chart, gene in _placed(a):
        ea, eb = a.archive(gene, chart), b.archive(gene, chart)
        assert sorted(ea.elites) == sorted(eb.elites)
        assert ea.best_logL() == pytest.approx(eb.best_logL())


def test_the_two_paths_agree_on_the_task_digest(tmp_path):
    """One command and two commands ask the same questions.

    The framework digests agree, the parameters agree, so the task digests
    agree. That is what makes the two archives comparable rather than merely
    similar.
    """
    one = tmp_path / "one.h5"
    main(["run", *_ALNS, str(one), "--device", "cpu", "--model", "jc69",
          "--n-iters", "1500", "--cell", "0.2", "--seed", "0",
          "--no-halt"])
    plan_path = tmp_path / "plan.toml"
    main(["charts", *_ALNS, "--out", str(plan_path), "--model", "jc69"])
    two = tmp_path / "two.h5"
    main(["survey", str(_batch_beside(plan_path)), str(two), "--device", "cpu",
          "--n-iters", "1500", "--cell", "0.2", "--seed", "0",
          "--no-halt"])

    a, b = Survey.load(one), Survey.load(two)
    assert sorted(a.index()["task_digest"]) == sorted(b.index()["task_digest"])


def test_run_accepts_a_selection_threshold(tmp_path):
    out = tmp_path / "s.h5"
    main(["run", *_ALNS, str(out), "--device", "cpu", "--model", "jc69",
          "--n-iters", "1500", "--cell", "0.2", "--no-halt",
          "--tol", "0.5"])
    assert Survey.load(out).charts


# ---- the emitted files must be ones the survey accepts ---------------------

def test_the_written_framework_survives_being_built(tmp_path):
    """Label validation is not enough: every chosen triangle must embed too.

    ``AnchorTriangle.from_anchors`` refuses a chart below the quality and
    overlap thresholds, so a selection policy that ignored them would emit a
    framework that ``hifuku survey`` then refuses to build.
    """
    from hifuku.framework import Framework
    from hifuku.survey_io import SurveyRun
    duplicate = tmp_path / "geneD.fasta"
    duplicate.write_bytes(Path(_ALNS[0]).read_bytes())   # a copy of geneA
    out = tmp_path / "f.toml"
    main(["charts", *_ALNS, str(duplicate), "--out", str(out), "--model", "jc69"])
    framework = Framework.build(FrameworkSpec.from_toml(out))   # must not raise
    SurveyRun.prepare(Batch.from_toml(_batch_beside(out)), framework,
                      device="cpu")                             # nor this


def test_selection_measures_the_trees_the_framework_builds(tmp_path,
                                                            monkeypatch):
    """Charts are chosen on the anchor trees that the survey will use.

    ``--min-occupancy`` is written into the framework, so a survey builds each
    anchor tree without the taxa that carry too little of the gene.  The
    selection must measure those same trees, or it chooses charts for trees
    that the survey never builds.
    """
    import hifuku.charts
    from hifuku.framework import Framework
    # A copy of geneA in which one taxon carries a quarter of the alignment,
    # so that a floor of 0.5 removes it from that gene's tree.
    sparse = tmp_path / "geneD.fasta"
    lines = Path(_ALNS[0]).read_text().splitlines()
    sequence = lines.index(">T01      ") + 1
    width = len(lines[sequence])
    lines[sequence] = lines[sequence][: width // 4] + "-" * (width - width // 4)
    sparse.write_text("\n".join(lines) + "\n")

    measured = {}
    real_chart_table = hifuku.charts.chart_table

    def recording_chart_table(trees, labels, metric, *args, **kwargs):
        measured.update({label: set(tree.leaf_labels)
                         for label, tree in zip(labels, trees)})
        return real_chart_table(trees, labels, metric, *args, **kwargs)

    monkeypatch.setattr(hifuku.charts, "chart_table", recording_chart_table)
    out = tmp_path / "f.toml"
    main(["charts", *_ALNS, str(sparse), "--out", str(out), "--model", "jc69",
          "--min-occupancy", "0.5"])
    framework = Framework.build(FrameworkSpec.from_toml(out))

    built = {info.label: set(info.nj_tree.leaf_labels)
             for info in framework.alignments}
    assert "T01" not in built["geneD"], "the fixture should drop a taxon"
    assert measured == built


@pytest.mark.skipif(not (NCLDV_MARKERS / "capsid.faa").exists(), reason="NCLDV markers absent")
@pytest.mark.parametrize("order", [
    # A shuffle of the eleven files moves every position that the reversal
    # moves, so the reversal finds no fault of its own.
    pytest.param("reversed", marks=pytest.mark.nested), "shuffled"])
def test_the_charts_do_not_depend_on_the_order_of_the_files(tmp_path, order):
    """One set of alignments gives the same framework and batch files in any
    order.  The selection and the assignment break ties by position, and a
    chart's anchor order fixes its corners, so files taken in the order given
    chose other charts, or one chart mirrored."""
    import random
    paths = sorted(str(p) for p in NCLDV_MARKERS.glob("*.faa"))
    other = paths[::-1] if order == "reversed" else random.Random(7).sample(paths, len(paths))
    assert other != paths
    texts = []
    for name, given in (("a", paths), ("b", other)):
        out = tmp_path / name / "f.toml"
        out.parent.mkdir()
        main(["charts", *given, "--out", str(out), "--model", "lg"])
        texts.append((out.read_text(), _batch_beside(out).read_text()))
    assert texts[0] == texts[1]


def test_selection_refuses_a_collapsed_triangle(tmp_path):
    """Two identical anchors give a triangle of zero quality, not a chart."""
    from hifuku.charts import chart_table
    from hifuku.cli import _load_pool
    from hifuku.metric import BranchScoreMetric
    duplicate = tmp_path / "geneD.fasta"
    duplicate.write_bytes(Path(_ALNS[0]).read_bytes())
    paths = [*_ALNS, str(duplicate)]
    labels = ["geneA", "geneB", "geneC", "geneD"]
    _tt, trees, _m = _load_pool(paths, labels, "jc69")
    table = chart_table(trees, labels, BranchScoreMetric(w=0.0))

    collapsed = [row for row, (a, b, c) in enumerate(table.triples)
                 if table.Q[row] == 0.0]
    assert collapsed, "the fixture should contain a collapsed triangle"
    assert not set(collapsed) & set(table.select().tolist())


def test_the_selection_defaults_match_what_the_survey_enforces():
    from hifuku.constants import ANCHOR_Q_MIN, B_FRAC_THRESHOLD
    defaults = SelectionParams()
    assert defaults.q_min == ANCHOR_Q_MIN
    assert defaults.b_frac_min == B_FRAC_THRESHOLD


# ---- searching for the anchors ---------------------------------------------

_NCLDV_ABSENT = pytest.mark.skipif(
    not (NCLDV_MARKERS / "capsid.faa").exists(), reason="NCLDV markers absent")


def _ncldv():
    return sorted(str(p) for p in NCLDV_MARKERS.glob("*.faa"))


@_NCLDV_ABSENT
def test_charts_with_an_anchor_count_searches_and_writes_the_table(tmp_path):
    import tomllib

    out = tmp_path / "f.toml"
    main(["charts", *_ncldv(), "--out", str(out), "--anchors", "4",
          "--draws", "3", "--seed", "2"])
    raw = tomllib.loads(out.read_text())
    assert len(raw["charts"]) >= 1
    assert raw["search"]["draws"] == 3
    assert raw["search"]["seed"] == 2
    # Every alignment is still surveyed, anchor or not.
    assert len(raw["alignments"]) == len(_ncldv())


@_NCLDV_ABSENT
def test_a_searched_framework_charts_every_gene(tmp_path):
    out = tmp_path / "f.toml"
    main(["charts", *_ncldv(), "--out", str(out), "--anchors", "4",
          "--draws", "3", "--seed", "2"])
    batch = Batch.from_toml(_batch_beside(out))
    placed = sorted(g for unit in batch.work for g in unit.genes)
    assert placed == sorted(Path(p).stem for p in _ncldv())


@_NCLDV_ABSENT
def test_the_anchors_are_as_many_as_were_asked_for(tmp_path):
    import tomllib

    out = tmp_path / "f.toml"
    main(["charts", *_ncldv(), "--out", str(out), "--anchors", "4",
          "--draws", "3", "--seed", "2"])
    raw = tomllib.loads(out.read_text())
    named = {a for chart in raw["charts"] for a in chart["anchors"]}
    assert len(named) <= 4


def test_charts_without_an_anchor_count_is_unchanged(tmp_path):
    """The existing command keeps its behavior, and writes no search table."""
    import tomllib

    out = tmp_path / "f.toml"
    main(["charts", *_ALNS, "--out", str(out), "--model", "jc69"])
    assert "search" not in tomllib.loads(out.read_text())


def test_a_searched_framework_is_built_and_surveyed(tmp_path):
    """A searched framework must survive the build and the survey it is for.

    Searching writes a framework whose alignments outnumber its anchors, which
    the unsearched command never produced: every alignment was an anchor there.
    ``Framework.build`` reads them all, so the shape the search introduces is
    taken through the build and the survey it exists to set up.

    This runs on the synthetic genes rather than the marker set, so the search
    path keeps its coverage on a checkout that carries no markers.
    """
    from hifuku.framework import Framework
    from hifuku.survey_io import SurveyRun
    import tomllib

    out = tmp_path / "f.toml"
    main(["charts", *_ALNS, "--out", str(out), "--model", "jc69",
          "--anchors", "3"])
    raw = tomllib.loads(out.read_text())
    assert raw["search"]["exhaustive"] is True
    assert "confidence" not in raw["search"], \
        "an exhaustive search states no sampling claim"

    framework = Framework.build(FrameworkSpec.from_toml(out))   # must not raise
    SurveyRun.prepare(Batch.from_toml(_batch_beside(out)), framework,
                      device="cpu")                             # nor this


def test_an_anchor_count_of_zero_is_refused(tmp_path):
    """Zero anchors must not fall through to charting on every alignment."""
    with pytest.raises(SystemExit):
        main(["charts", *_ALNS, "--out", str(tmp_path / "f.toml"),
              "--model", "jc69", "--anchors", "0"])


@_NCLDV_ABSENT
def test_the_output_states_rank_rather_than_quality(capsys, tmp_path):
    """The sample supports a claim about rank, and the wording must say so.

    The probability shown is the one the draws earn.  Three draws put the best
    of them in the best 5% with probability 1 - 0.95^3, which is 14%, and the
    95% that the default draw count would earn must not appear.
    """
    main(["charts", *_ncldv(), "--out", str(tmp_path / "f.toml"),
          "--anchors", "4", "--draws", "3", "--seed", "2"])
    said = capsys.readouterr().out
    assert "best 5%" in said
    assert "14%" in said
    assert "95%" not in said
    assert "best framework" not in said


@_NCLDV_ABSENT
def test_a_searched_framework_repeats_from_its_seed(tmp_path):
    import tomllib

    first, second = tmp_path / "a.toml", tmp_path / "b.toml"
    for out in (first, second):
        main(["charts", *_ncldv(), "--out", str(out), "--anchors", "4",
              "--draws", "3", "--seed", "5"])
    a, b = (tomllib.loads(p.read_text()) for p in (first, second))
    assert a["charts"] == b["charts"]
    assert a["search"]["score"] == pytest.approx(b["search"]["score"])


def test_an_anchor_count_larger_than_the_gene_set_is_refused(tmp_path):
    with pytest.raises(SystemExit):
        main(["charts", *_ALNS, "--out", str(tmp_path / "f.toml"),
              "--model", "jc69", "--anchors", "9"])
