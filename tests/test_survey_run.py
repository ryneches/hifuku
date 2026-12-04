"""Running a batch inside a framework somebody else built.

The runner used to build the charts itself, which is why two runs over one
alignment pool could not be compared: each had its own trees and nothing said
they agreed. It now takes a framework and does the work inside it.
"""
import numpy as np
import pytest

from hifuku.batch import Batch, WorkSpec
from hifuku.framework import Framework, FrameworkSpec
from hifuku.survey_io import Survey, SurveyRun


@pytest.fixture
def framework(synthetic_spec):
    return Framework.build(synthetic_spec)


@pytest.fixture
def batch(synthetic_spec):
    return Batch(framework=synthetic_spec, label="pass1",
                 work=[WorkSpec(chart=0, genes=["gA", "gB"])],
                 params={"n_iters": 200, "converge": False}, gpu_params={})


def test_a_run_carries_the_digest_of_the_framework_it_ran_in(batch, framework):
    """A run outside its framework means nothing, so it never travels alone."""
    survey = Survey.run(batch, framework, device="cpu")
    assert survey.runs[0].framework_digest == framework.digest()


def test_the_runner_does_not_rebuild_the_trees(batch, framework, monkeypatch):
    """The framework is built once and every batch inherits it.

    Rebuilding here would put a second neighbor-joining pass on every batch, and
    over a few thousand taxa that is minutes a batch for trees the framework
    already holds.
    """
    import hifuku.nj

    def _refuse(*args, **kwargs):
        raise AssertionError("the runner rebuilt a tree")

    monkeypatch.setattr(hifuku.nj, "nj_tree", _refuse)
    monkeypatch.setattr(hifuku.nj, "tree_distances", _refuse)
    Survey.run(batch, framework, device="cpu")


def test_every_record_is_stamped_with_both_digests(batch, framework):
    """What was asked and what came back, on the record, not at save time."""
    survey = Survey.run(batch, framework, device="cpu")
    asked = {t.digest for t in
             SurveyRun.prepare(batch, framework, device="cpu").tasks}
    for record in survey.runs[0].surveys:
        assert len(record.result_digest) == 64
        assert record.task_digest in asked


def test_a_gene_is_surveyed_on_a_chart_it_does_not_anchor(synthetic_spec):
    """The property the split preserves, end to end.

    The chart is anchored by gA, gB and gC, and the survey runs on gB alone.
    Nothing about the chart depends on which of them is surveyed.
    """
    framework = Framework.build(synthetic_spec)
    batch = Batch(framework=synthetic_spec, label="one",
                  work=[WorkSpec(chart=0, genes=["gB"])],
                  params={"n_iters": 200, "converge": False}, gpu_params={})
    survey = Survey.run(batch, framework, device="cpu")
    assert [r.gene for r in survey.runs[0].surveys] == ["gB"]
    assert framework.charts[0].anchors == ("gA", "gB", "gC")


def test_two_batches_meet_in_one_file(tmp_path, synthetic_spec):
    """The point of the whole split, exercised through the runner.

    Two batches with different budgets survey different genes on one framework,
    and the second is appended to the file the first wrote.
    """
    framework = Framework.build(synthetic_spec)
    first = Batch(framework=synthetic_spec, label="sketch",
                  work=[WorkSpec(chart=0, genes=["gA"])],
                  params={"n_iters": 200, "cell": 0.05, "converge": False},
                  gpu_params={})
    second = Batch(framework=synthetic_spec, label="deep",
                   work=[WorkSpec(chart=0, genes=["gB"])],
                   params={"n_iters": 400, "cell": 0.01, "converge": False},
                   gpu_params={})
    path = tmp_path / "project.h5"
    survey = Survey.run(first, framework, device="cpu")
    survey.save(path, device="cpu")
    survey.append_run(path, Survey.run(second, framework,
                                       device="cpu").runs[0])

    index = Survey.load(path).index()
    assert len(index) == 2
    assert sorted(index["cell"]) == [0.01, 0.05]
    assert {l.decode() if isinstance(l, bytes) else l
            for l in index["label"]} == {"sketch", "deep"}


def test_an_edit_after_the_build_does_not_reach_the_survey(tmp_path, synthetic_spec):
    """A framework holds the bytes of each alignment it was built from.

    Surveying against changed sequences would put the results on coordinates
    that no longer describe them, so the survey reads the bytes the framework
    holds, and an edit to the file after the build changes nothing.
    """
    framework = Framework.build(synthetic_spec)
    batch = Batch(framework=synthetic_spec, label="x",
                  work=[WorkSpec(chart=0, genes=["gA"])],
                  params={"n_iters": 200, "converge": False, "seed": 0},
                  gpu_params={})
    before = Survey.run(batch, framework, device="cpu").runs[0].surveys[0]
    from pathlib import Path
    p = Path(synthetic_spec.alignments["gA"])
    p.write_text(p.read_text().replace("EEEEFFFFPP", "EEEEFFFFPY"))
    after = Survey.run(batch, framework, device="cpu").runs[0].surveys[0]
    assert after.archive.n_filled == before.archive.n_filled
    assert after.state_digest == before.state_digest


def test_the_run_records_what_each_gene_cost(batch, framework):
    survey = Survey.run(batch, framework, device="cpu")
    run = survey.runs[0]
    for record in run.surveys:
        assert record.wall_seconds > 0.0
        assert record.device_seconds == 0.0
    assert run.timing["survey/wall"] > 0.0
    assert run.timing["started"] <= run.timing["finished"]


def test_a_device_parameter_on_a_host_run_raises(synthetic_spec, framework):
    """A setting that would do nothing is an error, not a silent no-op."""
    batch = Batch(framework=synthetic_spec, label="x",
                  work=[WorkSpec(chart=0, genes=["gA"])],
                  params={"n_iters": 200}, gpu_params={"extent": 8.0})
    with pytest.raises(ValueError, match="cpu run"):
        SurveyRun.prepare(batch, framework, device="cpu")


def test_each_record_carries_the_precision_its_engine_computed_at(batch,
                                                                  framework):
    """The record says how precisely its engine computed what it stores."""
    run = SurveyRun.prepare(batch, framework, device="cpu")
    record = run.execute(run.tasks[0])
    assert record.precision == dict(run.backend.caps.precision)
    assert set(record.precision) == {"logL", "z", "edge_len"}


def test_the_survey_log_closes_with_the_shoreline(batch, framework, capsys):
    """The default reporter ends each survey's lines with its shoreline."""
    run = SurveyRun.prepare(batch, framework, device="cpu")
    record = run.execute(run.tasks[0], monitor=None)
    err = capsys.readouterr().err.splitlines()
    assert err[-1].startswith("  shorelines close below z = ")
    assert not hasattr(record, "shoreline")


def test_a_task_that_never_ran_is_left_out(batch, framework):
    """A run holds what was done, not what was asked."""
    run = SurveyRun.prepare(batch, framework, device="cpu")
    run.execute(run.tasks[0])
    finished = run.finish()
    assert [r.gene for r in finished.surveys] == ["gA"]
