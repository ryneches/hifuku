"""Tests for the survey plan, the work unit, and the run.

A plan is one small text file that names the alignments, the charts and the run
parameters.  It validates its own labels, so a typo raises where the user wrote
it rather than deep inside a run loop.

A task addresses one gene on one chart.  It holds labels and scalars, so it
travels to another host as data, and its key is a digest of everything that
decides the result.  A caller that wants to resume writes
``if task.key() in done: continue``.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from hifuku.survey_io import ChartSpec, Survey, SurveyPlan, SurveyRun, SurveyTask

_SYNTH = Path(__file__).resolve().parents[1] / "datasets" / "synthetic_2d"

pytestmark = pytest.mark.skipif(not (_SYNTH / "geneA.fasta").exists(),
                                reason="synthetic dataset absent")


def _pool():
    return {g: str(_SYNTH / f"gene{g}.fasta") for g in ("A", "B", "C")}


def _plan(**kw):
    base = dict(
        sequence_alignments=_pool(),
        charts=[ChartSpec(anchors=("A", "B", "C"), genes=["A", "B"])],
        model="jc69",
        params={"cell": 0.125, "n_iters": 2000, "seed": 0, "logl_margin": 15.0,
                "converge": False},
    )
    base.update(kw)
    return SurveyPlan(**base)


# ---- plan validation -------------------------------------------------------

def test_a_valid_plan_constructs():
    plan = _plan()
    assert len(plan.charts) == 1
    assert plan.model == "jc69"


def test_an_unknown_anchor_label_raises():
    with pytest.raises(ValueError, match="Z"):
        _plan(charts=[ChartSpec(anchors=("A", "B", "Z"), genes=["A"])])


def test_an_unknown_gene_label_raises():
    with pytest.raises(ValueError, match="Q"):
        _plan(charts=[ChartSpec(anchors=("A", "B", "C"), genes=["A", "Q"])])


def test_a_chart_with_a_repeated_anchor_raises():
    with pytest.raises(ValueError, match="distinct"):
        _plan(charts=[ChartSpec(anchors=("A", "B", "B"), genes=["A"])])


def test_a_chart_without_three_anchors_raises():
    with pytest.raises(ValueError, match="three"):
        _plan(charts=[ChartSpec(anchors=("A", "B"), genes=["A"])])


def test_an_unknown_parameter_name_raises():
    with pytest.raises(ValueError, match="n_iter"):
        _plan(params={"n_iter": 10})


def test_an_unknown_device_parameter_name_raises():
    with pytest.raises(ValueError, match="exent"):
        _plan(gpu_params={"exent": 4.0})


# ---- the plan file ---------------------------------------------------------

def test_the_plan_round_trips_through_toml(tmp_path):
    plan = _plan(description="round trip")
    path = tmp_path / "plan.toml"
    plan.to_toml(path)
    back = SurveyPlan.from_toml(path)
    assert back.sequence_alignments == plan.sequence_alignments
    assert back.model == plan.model
    assert back.w == plan.w
    assert back.min_occupancy == plan.min_occupancy
    assert back.description == plan.description
    assert back.params == plan.params
    assert [c.anchors for c in back.charts] == [c.anchors for c in plan.charts]
    assert [c.genes for c in back.charts] == [c.genes for c in plan.charts]


def test_the_occupancy_floor_round_trips_and_defaults(tmp_path):
    """A plan carries the floor, and a plan file written before it reads.

    A gene that reports capped distances usually wants this raised, so a plan
    has to be able to say so and to say it again on a re-run.
    """
    from hifuku.constants import MIN_TAXON_OCCUPANCY

    assert _plan().min_occupancy == MIN_TAXON_OCCUPANCY
    plan = _plan()
    plan.min_occupancy = 0.25
    path = tmp_path / "plan.toml"
    plan.to_toml(path)
    assert SurveyPlan.from_toml(path).min_occupancy == 0.25

    older = tmp_path / "older.toml"
    older.write_text("\n".join(
        line for line in path.read_text().splitlines()
        if not line.startswith("min_occupancy")))
    assert SurveyPlan.from_toml(older).min_occupancy == MIN_TAXON_OCCUPANCY


def test_a_hand_written_plan_file_reads(tmp_path):
    path = tmp_path / "plan.toml"
    path.write_text(textwrap.dedent(f"""
        description = "NCLDV core genes"
        model = "jc69"

        [params]
        n_iters = 2000
        checkpoint_every = 512

        [alignments]
        A = "{_SYNTH / 'geneA.fasta'}"
        B = "{_SYNTH / 'geneB.fasta'}"
        C = "{_SYNTH / 'geneC.fasta'}"

        [[charts]]
        anchors = ["A", "B", "C"]
        genes   = ["A", "B"]
    """))
    plan = SurveyPlan.from_toml(path)
    assert plan.description == "NCLDV core genes"
    assert plan.params["n_iters"] == 2000
    assert plan.params["checkpoint_every"] == 512
    assert plan.charts[0].anchors == ("A", "B", "C")
    assert plan.charts[0].genes == ["A", "B"]


def test_a_plan_file_with_a_bad_label_raises_on_read(tmp_path):
    path = tmp_path / "plan.toml"
    path.write_text(textwrap.dedent(f"""
        model = "jc69"
        [alignments]
        A = "{_SYNTH / 'geneA.fasta'}"
        B = "{_SYNTH / 'geneB.fasta'}"
        C = "{_SYNTH / 'geneC.fasta'}"
        [[charts]]
        anchors = ["A", "B", "MISSING"]
        genes   = ["A"]
    """))
    with pytest.raises(ValueError, match="MISSING"):
        SurveyPlan.from_toml(path)


def test_to_toml_writes_a_readable_file(tmp_path):
    path = tmp_path / "plan.toml"
    _plan().to_toml(path)
    text = path.read_text()
    assert "[alignments]" in text
    assert "[[charts]]" in text
    assert "[params]" in text


# ---- the work unit ---------------------------------------------------------

def test_a_task_round_trips_through_json():
    task = SurveyTask(chart=1, gene="A", digest="abc123")
    back = SurveyTask(**json.loads(json.dumps(task.as_dict())))
    assert back == task
    assert back.key() == "abc123"


def test_a_task_holds_no_live_objects():
    run = SurveyRun.prepare(_plan(), device="cpu")
    for task in run.tasks:
        for value in task.as_dict().values():
            assert isinstance(value, (str, int))


def test_every_chart_and_gene_gets_a_task():
    plan = _plan(charts=[
        ChartSpec(anchors=("A", "B", "C"), genes=["A", "B"]),
        ChartSpec(anchors=("B", "C", "A"), genes=["C"]),
    ])
    run = SurveyRun.prepare(plan, device="cpu")
    assert [(t.chart, t.gene) for t in run.tasks] == [
        (0, "A"), (0, "B"), (1, "C")]


def test_task_keys_are_unique_within_a_run():
    run = SurveyRun.prepare(_plan(), device="cpu")
    keys = [t.key() for t in run.tasks]
    assert len(set(keys)) == len(keys)


def test_a_task_key_changes_when_a_run_parameter_changes():
    a = SurveyRun.prepare(_plan(), device="cpu").tasks[0].key()
    b = SurveyRun.prepare(
        _plan(params={"cell": 0.125, "n_iters": 4000, "seed": 0,
                      "logl_margin": 15.0}), device="cpu").tasks[0].key()
    assert a != b


def test_a_task_key_changes_when_the_anchors_change():
    a = SurveyRun.prepare(_plan(), device="cpu").tasks[0].key()
    b = SurveyRun.prepare(
        _plan(charts=[ChartSpec(anchors=("B", "C", "A"), genes=["A", "B"])]),
        device="cpu").tasks[0].key()
    assert a != b


def test_a_task_key_is_stable_across_processes():
    """A worker on another host must recognize work that is already done."""
    script = textwrap.dedent(f"""
        import sys
        sys.path[:0] = {sys.path!r}
        from hifuku.survey_io import ChartSpec, SurveyPlan, SurveyRun
        plan = SurveyPlan(
            sequence_alignments={_pool()!r},
            charts=[ChartSpec(anchors=("A", "B", "C"), genes=["A", "B"])],
            model="jc69",
            params={{"cell": 0.125, "n_iters": 2000, "seed": 0,
                     "logl_margin": 15.0, "converge": False}})
        run = SurveyRun.prepare(plan, device="cpu")
        print(" ".join(t.key() for t in run.tasks))
    """)
    out = {subprocess.run([sys.executable, "-c", script], capture_output=True,
                          text=True, check=True).stdout.strip()
           for _ in range(2)}
    assert len(out) == 1
    local = " ".join(t.key() for t in SurveyRun.prepare(_plan(),
                                                        device="cpu").tasks)
    assert out.pop() == local


# ---- the run ---------------------------------------------------------------

def test_prepare_validates_every_chart_before_any_survey(tmp_path):
    """A bad triangle in the last chart must raise in seconds, not in hours."""
    dup = tmp_path / "dup.fasta"
    shutil.copy(_SYNTH / "geneA.fasta", dup)
    pool = _pool()
    pool["D"] = str(dup)
    plan = _plan(sequence_alignments=pool, charts=[
        ChartSpec(anchors=("A", "B", "C"), genes=["A"]),
        ChartSpec(anchors=("A", "D", "B"), genes=["A"]),   # A and D identical
    ])
    with pytest.raises(ValueError):
        SurveyRun.prepare(plan, device="cpu")


def test_execute_returns_a_record_for_one_task():
    run = SurveyRun.prepare(_plan(), device="cpu")
    record = run.execute(run.tasks[0])
    assert record.gene == "A"
    assert record.archive.n_filled > 0
    assert record.device == "cpu"
    assert record.model


def test_the_run_assembles_a_survey():
    run = SurveyRun.prepare(_plan(), device="cpu")
    for task in run.tasks:
        run.execute(task)
    survey = run.survey(description="two genes")
    assert isinstance(survey, Survey)
    assert survey.description == "two genes"
    assert survey.charts[0].genes == ["A", "B"]
    assert survey.n_taxa == 8


def test_a_survey_can_be_saved_and_loaded(tmp_path):
    run = SurveyRun.prepare(_plan(), device="cpu")
    for task in run.tasks:
        run.execute(task)
    out = tmp_path / "s.h5"
    run.survey().save(out)
    assert Survey.load(out).charts[0].genes == ["A", "B"]


def test_a_monitor_reaches_execute():
    run = SurveyRun.prepare(_plan(), device="cpu")
    seen = []
    run.execute(run.tasks[0], monitor=lambda iters, task: seen.append((iters, task)))
    assert seen
    assert all(t is run.tasks[0] for _, t in seen)


def test_skipping_a_finished_task_is_a_caller_idiom():
    """Resume stays in caller code.  The key is what makes it possible."""
    run = SurveyRun.prepare(_plan(), device="cpu")
    done = set()
    for task in run.tasks:
        if task.key() in done:
            continue
        run.execute(task)
        done.add(task.key())
    assert len(done) == len(run.tasks)
    assert len(run.survey().charts[0].surveys) == 2


# ---- the survey metric -----------------------------------------------------

def test_survey_metric_is_built_from_the_pool():
    from hifuku.anchor_triangle import CBSMetric
    run = SurveyRun.prepare(_plan(), device="cpu")
    for task in run.tasks:
        run.execute(task)
    survey = run.survey()
    metric = survey.metric
    assert isinstance(metric, CBSMetric)
    assert metric.w == survey.metric_w
    assert 0.0 <= metric.w <= 1.0


def test_survey_metric_survives_a_round_trip(tmp_path):
    run = SurveyRun.prepare(_plan(), device="cpu")
    for task in run.tasks:
        run.execute(task)
    out = tmp_path / "s.h5"
    run.survey().save(out)
    loaded = Survey.load(out)
    assert loaded.metric.w == pytest.approx(run.survey().metric.w)


# ---- Survey.run over the same machinery ------------------------------------

def test_survey_run_still_works():
    survey = Survey.run(_plan(), device="cpu", description="via Survey.run")
    assert survey.description == "via Survey.run"
    assert survey.charts[0].genes == ["A", "B"]
    assert survey.archive("A").n_filled > 0
