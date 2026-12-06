"""A replay of one stored leg shows whether its outcome follows from its inputs.

A seal shows that a record is unchanged and which state it started from.  It
cannot show that the end state follows from the inputs, because a forger with
the library can seal any end state.  Running the survey again can.  The engines
continue a survey bit for bit (``tests/test_lineage.py``), so a leg run again
from its parent's stored state, or from the seed, must end in the state digest
it recorded.

That is also why every checkpoint is kept.  Each leg of a chain is a short
replay of its own.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from conftest import make_run

from hifuku.batch import Batch, WorkSpec
from hifuku.digest import AB_INITIO
from hifuku.replay import replay_record
from hifuku.seal import ProvenanceError, record_task_digest, seal_record
from hifuku.survey_io import Survey, SurveyRun

PARAMS = dict(cell=0.05, seed=0, force_full_run=True, logl_margin=50.0,
              n_iters=1000)


def _legs(spec, framework, path, n_legs, params=PARAMS):
    """``n_legs`` sealed legs of gA through the file, and the project."""
    for leg in range(1, n_legs + 1):
        survey = Survey.load(path) if path.exists() else None
        batch = Batch(framework=spec, label=f"leg{leg}",
                      work=[WorkSpec(chart=0, genes=["gA"],
                                     resume=f"leg{leg - 1}" if leg > 1 else "")],
                      params=dict(params))
        run = SurveyRun.prepare(batch, framework, device="cpu", survey=survey)
        run.execute(run.tasks[0], monitor=False)
        if survey is None:
            Survey(framework=framework, runs=[run.finish()]).save(path)
        else:
            survey.append_run(path, run.finish())
    return Survey.load(path)


def _told_as(framework, record, *, n_iters):
    """``record`` resealed as a survey that started from nothing.

    This is what a forger with the library can do: state an origin and a
    budget, compute the task digest they give, and seal.  Every digest then
    matches, and only a replay can tell.
    """
    forged = dataclasses.replace(
        record, parent=AB_INITIO, parent_seal="", start_state="",
        n_iters=n_iters,
        task_params=dict(record.task_params, n_iters=n_iters),
        params=dict(record.params, n_iters=n_iters),
        precision=dict(record.precision))
    forged.task_digest = record_task_digest(forged, framework)
    seal_record(forged, framework)
    return forged


def _alone(framework, record):
    """A survey holding only ``record``, in a run of its own."""
    run = make_run(framework, "told", [record])
    return Survey(framework=framework, runs=[run]), run


def test_a_leg_from_the_seed_replays(synthetic_spec, framework, tmp_path):
    project = _legs(synthetic_spec, framework, tmp_path / "p.h5", 1)
    replay = replay_record(project, "leg1", "gA")
    assert replay.matches
    assert replay.recorded == project.run_by_label("leg1").surveys[0] \
        .state_digest


def test_a_continued_leg_replays_from_its_parent(synthetic_spec, framework,
                                                 tmp_path):
    project = _legs(synthetic_spec, framework, tmp_path / "p.h5", 3)
    for leg in ("leg2", "leg3"):
        assert replay_record(project, leg, "gA").matches


def test_a_resumed_leg_told_as_ab_initio_does_not_replay(
        synthetic_spec, framework, tmp_path):
    """The failure this guards against, with the leg's own budget.

    The second leg of a chain, resealed as a survey that started from nothing
    and made 1000 variations.  A survey from the seed that makes 1000
    variations does not end where this one did.
    """
    project = _legs(synthetic_spec, framework, tmp_path / "p.h5", 2)
    second = project.run_by_label("leg2").surveys[0]
    forged = _told_as(framework, second, n_iters=1000)
    survey, run = _alone(framework, forged)
    assert survey.verify() == []
    assert not replay_record(survey, run, "gA").matches


def test_a_chain_told_as_one_survey_replays_only_because_it_equals_one(
        synthetic_spec, framework, tmp_path):
    """The limit of what any digest or replay can show.

    Two legs of 1000 variations, resealed as one survey of 2000 from the seed.
    The engines continue a survey bit for bit, so an unbroken survey of 2000
    variations ends in exactly this state, and the replay agrees.  The claim
    about the outcome is true.  The claim about how it was made is not, and no
    replay can see the difference.  What the library refuses is to make such a
    record itself, and what it keeps is every leg: a file that holds the two
    legs shows the chain whatever another record says.
    """
    project = _legs(synthetic_spec, framework, tmp_path / "p.h5", 2)
    second = project.run_by_label("leg2").surveys[0]
    forged = _told_as(framework, second, n_iters=2000)
    survey, run = _alone(framework, forged)
    assert replay_record(survey, run, "gA").matches


def _with_tally_changed(framework, record):
    """``record`` with one tally count changed, and sealed again."""
    moves = record.moves.copy()
    moves[-1, 0, 0] += 1
    forged = dataclasses.replace(record, moves=moves,
                                 precision=dict(record.precision))
    seal_record(forged, framework)
    return forged


def test_a_leg_replays_its_landscape_and_tally(synthetic_spec, framework,
                                              tmp_path):
    project = _legs(synthetic_spec, framework, tmp_path / "p.h5", 2)
    for leg in ("leg1", "leg2"):
        replay = replay_record(project, leg, "gA")
        assert replay.matches
        assert replay.differs == ()


def test_a_resealed_tally_does_not_replay_and_says_so(synthetic_spec,
                                                     framework, tmp_path):
    project = _legs(synthetic_spec, framework, tmp_path / "p.h5", 1)
    forged = _with_tally_changed(
        framework, project.run_by_label("leg1").surveys[0])
    survey, run = _alone(framework, forged)
    replay = replay_record(survey, run, "gA")
    assert not replay.matches
    assert replay.recorded_result == replay.replayed_result
    assert replay.differs == ("moves",)


def test_a_record_that_does_not_match_its_seal_is_not_replayed(
        synthetic_spec, framework, tmp_path):
    project = _legs(synthetic_spec, framework, tmp_path / "p.h5", 1)
    project.run_by_label("leg1").surveys[0].n_iters = 5
    with pytest.raises(ProvenanceError):
        replay_record(project, "leg1", "gA")


def test_the_verify_command_passes_a_sound_file_and_its_replays(
        synthetic_spec, framework, tmp_path, capsys):
    from hifuku.cli import main
    path = tmp_path / "p.h5"
    _legs(synthetic_spec, framework, path, 2)
    with pytest.raises(SystemExit) as stop:
        main(["verify", str(path), "--replay", "leg1:gA",
              "--replay", "leg2:gA"])
    assert stop.value.code == 0
    out = capsys.readouterr().out
    assert "0 problems" in out
    assert out.count("ends in the recorded state") == 2


def test_the_verify_command_fails_a_changed_file(synthetic_spec, framework,
                                                 tmp_path, capsys):
    import h5py

    from hifuku.cli import main
    path = tmp_path / "p.h5"
    _legs(synthetic_spec, framework, path, 1)
    with h5py.File(path, "r+") as f:
        survey = next(iter(next(iter(f["runs"].values()))["surveys"].values()))
        survey.attrs["n_iters"] = 5
    with pytest.raises(SystemExit) as stop:
        main(["verify", str(path)])
    assert stop.value.code == 1
    assert "its seal does not match" in capsys.readouterr().out


_CUDA_OK = False
try:                                    # pragma: no cover - depends on the host
    from numba import cuda as _cuda
    _CUDA_OK = _cuda.is_available()
except Exception:                       # pragma: no cover
    _CUDA_OK = False


@pytest.fixture(scope="module")
def device_project(tmp_path_factory):
    """Two sealed device legs of geneB through the file, and the framework."""
    return _device_legs(tmp_path_factory, "cuda", n_iters=20000)


@pytest.fixture(scope="module")
def wgsl_project(tmp_path_factory):
    """Two sealed WebGPU legs of geneB through the file, and the framework."""
    return _device_legs(tmp_path_factory, "wgsl", n_iters=4096)


def _wgsl_ok():
    from tests.wgsl_support import device_reason
    return device_reason() is None


@pytest.mark.skipif(not _wgsl_ok(), reason="needs a WebGPU device")
def test_a_wgsl_leg_replays_on_the_wgsl_engine(wgsl_project):
    """A record names the engine that wrote it, and a replay runs that one."""
    project, _ = wgsl_project
    assert project.run_by_label("leg1").surveys[0].engine == "wgsl"
    assert replay_record(project, "leg1", "geneB").matches
    assert replay_record(project, "leg2", "geneB").matches


def _device_legs(tmp_path_factory, device, n_iters):
    from pathlib import Path

    from hifuku.framework import Framework, FrameworkSpec

    data = Path(__file__).resolve().parents[1] / "datasets" / "synthetic_2d"
    genes = ("geneA", "geneB", "geneC")
    spec = FrameworkSpec(alignments={g: str(data / f"{g}.fasta") for g in genes},
                         charts=[genes], model="auto", min_occupancy=0.0)
    framework = Framework.build(spec)
    params = dict(seed=0, force_full_run=True, logl_margin=50.0, n_walkers=32,
                  walk_steps=8, n_iters=n_iters)
    path = tmp_path_factory.mktemp(device) / "device.h5"
    for leg in (1, 2):
        survey = Survey.load(path) if path.exists() else None
        batch = Batch(framework=spec, label=f"leg{leg}",
                      work=[WorkSpec(chart=0, genes=["geneB"],
                                     resume="leg1" if leg == 2 else "")],
                      params=params)
        run = SurveyRun.prepare(batch, framework, device=device, survey=survey)
        run.execute(run.tasks[0], monitor=False)
        if survey is None:
            Survey(framework=framework, runs=[run.finish()]).save(path)
        else:
            survey.append_run(path, run.finish())
    return Survey.load(path), framework


@pytest.mark.skipif(not _CUDA_OK, reason="CUDA required")
def test_a_device_leg_replays(device_project):
    project, _ = device_project
    assert replay_record(project, "leg1", "geneB").matches
    assert replay_record(project, "leg2", "geneB").matches


@pytest.mark.skipif(not _CUDA_OK, reason="CUDA required")
def test_a_device_leg_replays_its_landscape_and_tally(device_project):
    project, framework = device_project
    leg = project.run_by_label("leg2").surveys[0]
    assert leg.moves[1:].sum() > 0
    replay = replay_record(project, "leg2", "geneB")
    assert replay.matches
    assert replay.differs == ()
    forged = _with_tally_changed(framework,
                                 project.run_by_label("leg1").surveys[0])
    survey, run = _alone(framework, forged)
    replay = replay_record(survey, run, "geneB")
    assert not replay.matches
    assert replay.differs == ("moves",)


# ---- records on disk -----------------------------------------------------------

#: The synthetic move-mix run.  Its records are of schema 15 and store the
#: retired fields ``legacy_qd_halt`` and ``legacy_binning`` as False.  A test
#: copies a file to its own directory before it opens it, and never writes the
#: original.
SYNTHETIC_RUN = (Path(__file__).parents[1] / "datasets" / "reference-surveys"
                 / "explore-20261120T063308Z")


def _copied(name, tmp_path):
    import shutil
    source = SYNTHETIC_RUN / name
    path = tmp_path / source.name
    shutil.copy(source, path)
    return Survey.load(path)


#: The CUDA records of SYNTHETIC_RUN were made by a peel that multiplied each
#: node's partials by a float32 reciprocal of the largest one.  The CUDA walk's
#: peel rescales by a power of two, so those records do not replay bit for bit
#: until the run is recorded again.  Only the replay's comparison may fail: an
#: error while the file loads or the replay runs is a failure of its own.
_RERECORD = pytest.mark.xfail(
    strict=True, raises=AssertionError,
    reason="SYNTHETIC_RUN was recorded before the CUDA walk rescaled by a "
           "power of two; it is to be recorded again")


@pytest.mark.skipif(not _CUDA_OK, reason="CUDA required")
@_RERECORD
def test_a_record_that_stores_the_retired_fields_replays(tmp_path):
    survey = _copied("geneB__m0-s0.h5", tmp_path)
    run = survey.run_by_label("geneB__m0-s0-L1")
    record = run.surveys[0]
    assert record.params["legacy_qd_halt"] is False
    assert record.gpu_params["legacy_binning"] is False
    # The segment ends before the QD-score rule can halt, so the driver warns.
    with pytest.warns(RuntimeWarning):
        replayed = replay_record(survey, run.label, record.gene)
    assert replayed.matches


@pytest.mark.skipif(not _CUDA_OK, reason="CUDA required")
@_RERECORD
def test_a_record_that_halted_replays_its_halt(tmp_path):
    """The QD-score rule stops the replay at the checkpoint the record states."""
    survey = _copied("geneB__m0-s0.h5", tmp_path)
    run = survey.run_by_label("geneB__m0-s0-L6")
    record = run.surveys[0]
    assert record.converged
    assert replay_record(survey, run.label, record.gene).matches
