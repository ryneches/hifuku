"""A survey record cannot claim a history it did not have.

Each test here attempts one forgery and asserts that the library refuses it or
reports it.  The forgeries come from a real failure.  A script resumed surveys
by calling the driver directly, and built each record by hand.  The records
took the default parent, ab initio, and stated the total budget of the chain.
The script then wrote each round over the file of the round before.  Every
resumed leg read as a survey that started from nothing, and no intermediate
state was left to show otherwise.

The rules these tests hold the library to:

1. A record is ab initio if and only if the engine seeded it.
2. A survey file is never overwritten.
3. A continuation names its parent by the parent's seal, and the engine states
   the digest of the state it started from.  To give a record another origin,
   a forger must find another state with the same digest.
4. Every value a record states is sealed, and a file whose values do not match
   their seals does not load.
"""
from __future__ import annotations

import dataclasses
import json

import h5py
import numpy as np
import pytest

from tests.conftest import four_taxon_spec, make_record, make_run
from tests.scheduling import copy_of, shared_folder

from hifuku.batch import Batch, WorkSpec
from hifuku.framework import Framework
from hifuku.digest import AB_INITIO
from hifuku.driver import run_survey
from hifuku.seal import (ProvenanceError, archive_state, record_problems,
                         seal_record)
from hifuku.survey_io import Survey, SurveyRecord, SurveyRun

PARAMS = dict(cell=0.05, seed=0, force_full_run=True, logl_margin=50.0,
              n_iters=1000)


def _leg_batch(spec, label, resume=""):
    return Batch(framework=spec, label=label,
                 work=[WorkSpec(chart=0, genes=["gA"], resume=resume)],
                 params=dict(PARAMS))


def _first_leg(spec, framework, path):
    """One sealed leg of gA, written to ``path``, and the project read back."""
    run = SurveyRun.prepare(_leg_batch(spec, "leg1"), framework, device="cpu")
    run.execute(run.tasks[0], monitor=False)
    Survey(framework=framework, runs=[run.finish()]).save(path)
    return Survey.load(path)


def _write_project(folder):
    """The project file of :func:`project`, with its alignments, in ``folder``."""
    spec = four_taxon_spec(folder)
    _first_leg(spec, Framework.build(spec), folder / "project.h5")


@pytest.fixture
def project(tmp_path_factory, tmp_path):
    """A project file holding one sealed leg, and its path.

    The leg is surveyed once per suite run.  Each test gets its own copy of
    the file, read afresh, so a test that edits the file edits only its copy.
    The framework digest is the digest of the alignments' content, so the
    copy agrees with the ``framework`` fixture of the test.
    """
    folder = shared_folder(tmp_path_factory, "test_provenance-project",
                           _write_project)
    path = copy_of(folder / "project.h5", tmp_path / "project.h5")
    return Survey.load(path), path


@pytest.fixture
def leg(project):
    """The sealed record of the first leg."""
    survey, _path = project
    return survey.run_by_label("leg1").surveys[0]


# ---------------------------------------------------------------------------
# The engine says where a survey started

class TestTheEngineSaysWhereASurveyStarted:

    @pytest.fixture
    def engine(self, synthetic_spec, framework):
        run = SurveyRun.prepare(_leg_batch(synthetic_spec, "e"), framework,
                                device="cpu")
        task = run.tasks[0]
        return run.backend, run.context(task), run.params

    def test_a_seeded_survey_reports_no_start_state(self, engine):
        backend, ctx, params = engine
        assert run_survey(backend, ctx, params, monitor=False).start_state == ""

    def test_a_resumed_survey_reports_the_state_it_resumed(self, engine):
        backend, ctx, params = engine
        first = run_survey(backend, ctx, params, monitor=False)
        second = run_survey(backend, ctx, params, monitor=False,
                            resume=first.snapshot)
        assert second.start_state == archive_state(
            first.archive, first.history, first.snapshot,
            landscape=first.landscape, moves=first.moves, qd=first.qd)
        assert second.start_state != ""

    def test_a_resume_that_does_not_restore_every_niche_is_refused(
            self, engine):
        backend, ctx, params = engine
        first = run_survey(backend, ctx, params, monitor=False)
        short = dataclasses.replace(first.snapshot,
                                    keys=np.asarray(first.snapshot.keys)[:-1])
        with pytest.raises(ValueError, match="did not land"):
            run_survey(backend, ctx, params, monitor=False, resume=short)


# ---------------------------------------------------------------------------
# A record says where it started, and cannot say otherwise

class TestARecordCannotChooseItsOrigin:

    def test_a_record_must_say_where_it_started(self, leg):
        with pytest.raises(TypeError, match="does not say where it started"):
            SurveyRecord(gene="gA", archive=leg.archive)

    def test_a_record_built_by_hand_cannot_be_saved(self, framework, leg,
                                                    tmp_path):
        """The pattern of the failure: a record built outside the library."""
        by_hand = SurveyRecord(gene="gA", archive=leg.archive, chart=0,
                               history=leg.history, parent=AB_INITIO,
                               n_iters=2000, snapshot=leg.snapshot)
        survey = Survey(framework=framework,
                        runs=[make_run(framework, "by-hand", [by_hand])])
        with pytest.raises(ProvenanceError, match="not sealed"):
            survey.save(tmp_path / "forged.h5")

    def test_a_resumed_result_cannot_be_recorded_as_ab_initio(
            self, synthetic_spec, framework, leg):
        """An ab initio task whose engine resumed is refused before sealing."""
        run = SurveyRun.prepare(_leg_batch(synthetic_spec, "leg2"), framework,
                                device="cpu")
        task = run.tasks[0]
        assert task.parent == AB_INITIO
        run._resume[(task.chart, task.gene)] = (leg.snapshot, "")
        with pytest.raises(ProvenanceError, match="started from state"):
            run.execute(task, monitor=False)

    def test_an_ab_initio_record_with_a_start_state_cannot_be_sealed(
            self, framework, leg):
        forged = dataclasses.replace(leg, start_state="s" * 64)
        with pytest.raises(ProvenanceError, match="ab initio record has no"):
            seal_record(forged, framework)

    def test_a_continuation_with_no_start_state_cannot_be_sealed(
            self, framework, project):
        survey, _path = project
        forged = make_record(framework, "gA",
                             parent_run=survey.run_by_label("leg1"))
        forged.start_state = ""
        with pytest.raises(ProvenanceError, match="continuation has all"):
            seal_record(forged, framework)

    def test_a_mix_other_than_the_one_asked_for_cannot_be_sealed(
            self, framework, leg):
        """The early sweep ran other mixes under the default mix's task."""
        ran = dict(leg.params, p_move_nni=leg.params["p_move_nni"] + 0.1,
                   p_move_slide=leg.params["p_move_slide"] - 0.1)
        forged = dataclasses.replace(leg, params=ran)
        with pytest.raises(ProvenanceError, match="p_move_nni"):
            seal_record(forged, framework)


# ---------------------------------------------------------------------------
# Every value of a sealed record is bound

def _set_logL(rec):
    key = rec.archive.keys[0]
    rec.archive.elites[key].logL += 1.0


def _set_z(rec):
    key = rec.archive.keys[0]
    rec.archive.elites[key].z += 1.0


def _set_newick(rec):
    key = rec.archive.keys[0]
    rec.archive.tree_source[key] = rec.archive.newick_at(key).replace(
        ":", ":1", 1)


def _set_rng(rec):
    rec.snapshot.rng["host"]["state"]["state"] += 1


def _set_keys(rec):
    keys = np.asarray(rec.snapshot.keys)
    object.__setattr__(rec.snapshot, "keys", keys[::-1].copy())


TAMPERS = {
    "budget in the executed parameters":
        lambda r: r.params.update(n_iters=r.params["n_iters"] * 2),
    "budget stated by the record": lambda r: setattr(r, "n_iters", 2000),
    "seed stated by the record": lambda r: setattr(r, "seed", 7),
    "asked move mix": lambda r: r.task_params.update(
        p_move_nni=r.task_params["p_move_nni"] + 0.1,
        p_move_slide=r.task_params["p_move_slide"] - 0.1),
    "asked parameters that are not a parameter set":
        lambda r: r.task_params.update(p_move_nni=0.5),
    "parent": lambda r: setattr(r, "parent", "some-run"),
    "parent seal": lambda r: setattr(r, "parent_seal", "p" * 64),
    "start state": lambda r: setattr(r, "start_state", "s" * 64),
    "engine": lambda r: setattr(r, "engine", "numba-cuda"),
    "halt": lambda r: setattr(r, "halted", not r.halted),
    "wall time": lambda r: setattr(r, "wall_seconds", r.wall_seconds + 1),
    "precision": lambda r: r.precision.update(logL="float16"),
    "a log-likelihood": _set_logL,
    "a residual": _set_z,
    "a tree": _set_newick,
    "the random state": _set_rng,
    "the parent list": _set_keys,
    "the history": lambda r: r.history.__setitem__((0, 1), 99.0),
}


@pytest.mark.parametrize("tamper", list(TAMPERS), ids=list(TAMPERS))
def test_changing_any_value_of_a_sealed_record_is_reported(framework, leg,
                                                           tamper):
    assert record_problems(leg, framework) == []
    TAMPERS[tamper](leg)
    assert record_problems(leg, framework) != []


# ---------------------------------------------------------------------------
# A changed file does not load

def _edit_attr(name, value):
    def edit(f):
        survey = next(iter(next(iter(f["runs"].values()))["surveys"].values()))
        survey.attrs[name] = value
    return edit


def _edit_params(f):
    survey = next(iter(next(iter(f["runs"].values()))["surveys"].values()))
    params = json.loads(survey.attrs["params"])
    params["n_iters"] = 2000
    survey.attrs["params"] = json.dumps(params, sort_keys=True)


def _edit_dataset(name, change):
    def edit(f):
        survey = next(iter(next(iter(f["runs"].values()))["surveys"].values()))
        data = survey[name][()]
        survey[name][...] = change(data)
    return edit


def _edit_snapshot_attr(name, change):
    def edit(f):
        survey = next(iter(next(iter(f["runs"].values()))["surveys"].values()))
        snap = survey["snapshot"]
        snap.attrs[name] = change(snap.attrs[name])
    return edit


def _edit_provenance(f):
    run = next(iter(f["runs"].values()))
    run.attrs["hostname"] = "elsewhere"


FILE_EDITS = {
    "budget attribute": _edit_attr("n_iters", 2000),
    "seed attribute": _edit_attr("seed", 7),
    "parent attribute": _edit_attr("parent", "some-run"),
    "engine attribute": _edit_attr("engine", "numba-cuda"),
    "cell attribute": _edit_attr("cell", 0.5),
    "executed parameters": _edit_params,
    "a log-likelihood": _edit_dataset("logL", lambda a: a + 1.0),
    "a residual": _edit_dataset("z", lambda a: a + 1.0),
    "the history": _edit_dataset("history", lambda a: a * 2.0),
    "the variation count": _edit_snapshot_attr("variations", lambda v: v + 1),
    "the gain counter": _edit_snapshot_attr("gain", lambda v: v + 1.0),
    "the run provenance": _edit_provenance,
}


@pytest.mark.parametrize("edit", list(FILE_EDITS), ids=list(FILE_EDITS))
def test_a_file_edited_after_sealing_does_not_load(project, edit):
    _survey, path = project
    with h5py.File(path, "r+") as f:
        FILE_EDITS[edit](f)
    with pytest.raises(ProvenanceError):
        Survey.load(path)


def test_an_edited_file_can_be_read_for_inspection_but_not_written(
        project, tmp_path):
    _survey, path = project
    with h5py.File(path, "r+") as f:
        _edit_attr("n_iters", 2000)(f)
    damaged = Survey.load(path, verify=False)
    assert damaged.verify() != []
    with pytest.raises(ProvenanceError):
        damaged.save(tmp_path / "copy.h5")


# ---------------------------------------------------------------------------
# Nothing is overwritten

def test_a_survey_file_is_never_overwritten(project):
    survey, path = project
    with pytest.raises(FileExistsError):
        survey.save(path)


def test_a_merge_never_overwrites_its_output(project, tmp_path):
    from hifuku.merge import merge
    _survey, path = project
    out = tmp_path / "merged.h5"
    out.write_bytes(b"somebody's data")
    with pytest.raises(FileExistsError):
        merge([path], out)
    assert out.read_bytes() == b"somebody's data"


# ---------------------------------------------------------------------------
# A continuation is bound to the state it started from

def test_a_parent_whose_state_was_changed_cannot_be_continued(
        synthetic_spec, framework, project):
    survey, _path = project
    parent = survey.run_by_label("leg1").surveys[0]
    parent.snapshot = dataclasses.replace(
        parent.snapshot, variations=parent.snapshot.variations + 1)
    with pytest.raises(ProvenanceError, match="cannot be continued"):
        SurveyRun.prepare(_leg_batch(synthetic_spec, "leg2", resume="leg1"),
                          framework, device="cpu", survey=survey)


def test_an_unsealed_record_cannot_be_continued(synthetic_spec, framework,
                                                project):
    survey, _path = project
    survey.run_by_label("leg1").surveys[0].seal = ""
    with pytest.raises(ValueError, match="no seal"):
        _leg_batch(synthetic_spec, "leg2", resume="leg1").tasks(
            framework, survey=survey)


def test_a_continuation_through_the_file_is_sealed_and_linked(
        synthetic_spec, framework, project):
    survey, path = project
    run = SurveyRun.prepare(_leg_batch(synthetic_spec, "leg2", resume="leg1"),
                            framework, device="cpu", survey=survey)
    run.execute(run.tasks[0], monitor=False)
    survey.append_run(path, run.finish())
    back = Survey.load(path)
    assert back.verify() == []
    first = back.run_by_label("leg1").surveys[0]
    second = back.run_by_label("leg2").surveys[0]
    assert second.parent == back.run_by_label("leg1").run_id
    assert second.parent_seal == first.seal
    assert second.start_state == first.state_digest
    index = back.index().sort("label")
    assert list(index["parent"]) == [AB_INITIO,
                                     back.run_by_label("leg1").run_id]


def test_a_batch_file_keeps_the_run_it_resumes(synthetic_spec, tmp_path):
    path = tmp_path / "batch.toml"
    _leg_batch(synthetic_spec, "leg2", resume="leg1").to_toml(path)
    assert Batch.from_toml(path).work[0].resume == "leg1"
