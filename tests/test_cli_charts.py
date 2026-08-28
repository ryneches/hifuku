"""Tests for the chart-selection command and the one-step run.

``hifuku charts`` closes the loop between the two specs: it writes exactly the
plan file ``hifuku survey`` consumes, so the explicit path is three commands and
nothing is hidden between them.  ``hifuku run`` collapses the first two, and
``--save-plan`` keeps the selection a caller can reproduce.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from hifuku.cli import build_parser, main
from hifuku.params import SelectionParams
from hifuku.survey_io import Survey, SurveyPlan

_SYNTH = Path(__file__).resolve().parents[1] / "datasets" / "synthetic_2d"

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


# ---- charts writes a runnable plan -----------------------------------------

def test_charts_writes_a_plan_that_loads(tmp_path):
    out = tmp_path / "plan.toml"
    main(["charts", *_ALNS, "--out", str(out), "--model", "jc69"])
    plan = SurveyPlan.from_toml(out)          # validates its own labels
    assert plan.charts
    assert set(plan.sequence_alignments) == {"geneA", "geneB", "geneC"}


def test_the_written_plan_needs_no_edits(tmp_path):
    """The point of the loop: charts emits what survey consumes."""
    plan_path = tmp_path / "plan.toml"
    main(["charts", *_ALNS, "--out", str(plan_path), "--model", "jc69"])
    out = tmp_path / "s.h5"
    main(["survey", str(plan_path), str(out), "--device", "cpu",
          "--n-iters", "1500", "--cell", "0.2", "--no-converge"])
    assert Survey.load(out).charts


def test_every_gene_reaches_a_chart(tmp_path):
    out = tmp_path / "plan.toml"
    main(["charts", *_ALNS, "--out", str(out), "--model", "jc69"])
    plan = SurveyPlan.from_toml(out)
    placed = {g for c in plan.charts for g in c.genes}
    assert placed == set(plan.sequence_alignments)


def test_charts_reports_what_it_chose(tmp_path, capsys):
    out = tmp_path / "plan.toml"
    main(["charts", *_ALNS, "--out", str(out), "--model", "jc69"])
    printed = capsys.readouterr().out
    assert "chart" in printed.lower()
    assert str(out) in printed


def test_a_pool_of_two_alignments_exits(tmp_path, capsys):
    with pytest.raises(SystemExit):
        main(["charts", _ALNS[0], _ALNS[1], "--out", str(tmp_path / "p.toml")])
    assert "three" in capsys.readouterr().err


# ---- run collapses the two steps -------------------------------------------

def test_run_produces_a_survey(tmp_path):
    out = tmp_path / "s.h5"
    main(["run", *_ALNS, str(out), "--device", "cpu", "--model", "jc69",
          "--n-iters", "1500", "--cell", "0.2", "--no-converge"])
    survey = Survey.load(out)
    assert survey.charts
    assert survey.charts[0].surveys


def test_save_plan_records_the_selection(tmp_path):
    out = tmp_path / "s.h5"
    plan_path = tmp_path / "plan.toml"
    main(["run", *_ALNS, str(out), "--device", "cpu", "--model", "jc69",
          "--n-iters", "1500", "--cell", "0.2", "--no-converge",
          "--save-plan", str(plan_path)])
    assert plan_path.exists()
    plan = SurveyPlan.from_toml(plan_path)
    assert plan.charts


def test_the_saved_plan_reproduces_the_same_charts(tmp_path):
    """A run nobody can reconstruct is not a result."""
    first = tmp_path / "a.h5"
    plan_path = tmp_path / "plan.toml"
    main(["run", *_ALNS, str(first), "--device", "cpu", "--model", "jc69",
          "--n-iters", "1500", "--cell", "0.2", "--no-converge",
          "--save-plan", str(plan_path)])
    second = tmp_path / "b.h5"
    main(["survey", str(plan_path), str(second), "--device", "cpu"])

    a, b = Survey.load(first), Survey.load(second)
    assert [c.anchors for c in a.charts] == [c.anchors for c in b.charts]
    assert [c.genes for c in a.charts] == [c.genes for c in b.charts]


def test_run_equals_the_two_step_path(tmp_path):
    """With one seed, one command and two commands give the same archives."""
    one = tmp_path / "one.h5"
    main(["run", *_ALNS, str(one), "--device", "cpu", "--model", "jc69",
          "--n-iters", "1500", "--cell", "0.2", "--seed", "0",
          "--no-converge"])

    plan_path = tmp_path / "plan.toml"
    main(["charts", *_ALNS, "--out", str(plan_path), "--model", "jc69"])
    two = tmp_path / "two.h5"
    main(["survey", str(plan_path), str(two), "--device", "cpu",
          "--n-iters", "1500", "--cell", "0.2", "--seed", "0",
          "--no-converge"])

    a, b = Survey.load(one), Survey.load(two)
    assert [c.anchors for c in a.charts] == [c.anchors for c in b.charts]
    for ca, cb in zip(a.charts, b.charts):
        assert ca.genes == cb.genes
        for gene in ca.genes:
            ea, eb = ca.archive(gene), cb.archive(gene)
            assert sorted(ea.elites) == sorted(eb.elites)
            assert ea.best_logL() == pytest.approx(eb.best_logL())


def test_run_accepts_a_selection_threshold(tmp_path):
    out = tmp_path / "s.h5"
    main(["run", *_ALNS, str(out), "--device", "cpu", "--model", "jc69",
          "--n-iters", "1500", "--cell", "0.2", "--no-converge",
          "--tol", "0.5"])
    assert Survey.load(out).charts


# ---- the emitted plan must be one the survey accepts -----------------------

def test_the_written_plan_survives_preparation(tmp_path):
    """Label validation is not enough: every chosen triangle must validate too.

    ``AnchorTriangle.from_anchors`` refuses a chart below the quality and
    overlap thresholds, so a selection policy that ignored them would emit a
    plan ``hifuku survey`` then refuses.
    """
    from hifuku.survey_io import SurveyRun
    duplicate = tmp_path / "geneD.fasta"
    duplicate.write_bytes(Path(_ALNS[0]).read_bytes())   # a copy of geneA
    out = tmp_path / "plan.toml"
    main(["charts", *_ALNS, str(duplicate), "--out", str(out), "--model", "jc69"])
    plan = SurveyPlan.from_toml(out)
    SurveyRun.prepare(plan, device="cpu")                # must not raise


def test_selection_refuses_a_collapsed_triangle(tmp_path):
    """Two identical anchors give a triangle of zero quality, not a chart."""
    from hifuku.charts import chart_table
    from hifuku.cli import _load_pool
    from hifuku.metric import CBSMetric
    duplicate = tmp_path / "geneD.fasta"
    duplicate.write_bytes(Path(_ALNS[0]).read_bytes())
    paths = [*_ALNS, str(duplicate)]
    labels = ["geneA", "geneB", "geneC", "geneD"]
    _tt, trees, _m = _load_pool(paths, labels, "jc69")
    table = chart_table(trees, labels, CBSMetric.for_anchors(trees, w=0.0))

    collapsed = [row for row, (a, b, c) in enumerate(table.triples)
                 if table.Q[row] == 0.0]
    assert collapsed, "the fixture should contain a collapsed triangle"
    assert not set(collapsed) & set(table.select().tolist())


def test_the_selection_defaults_match_what_the_survey_enforces():
    from hifuku.constants import ANCHOR_Q_MIN, B_FRAC_THRESHOLD
    defaults = SelectionParams()
    assert defaults.q_min == ANCHOR_Q_MIN
    assert defaults.b_frac_min == B_FRAC_THRESHOLD
