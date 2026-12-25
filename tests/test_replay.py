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

import pytest

from tests.conftest import four_taxon_spec, make_run
from tests.scheduling import copy_of, shared_folder

from hifuku.digest import AB_INITIO
from hifuku.replay import replay_record
from hifuku.seal import ProvenanceError, record_task_digest, seal_record
from hifuku.survey_io import Survey

from tests.small_surveys import HALTING
from tests.small_surveys import sealed_legs as _legs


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


def _write_chain(folder):
    """The project file of :func:`chain`, with its alignments, in ``folder``."""
    from hifuku.framework import Framework
    spec = four_taxon_spec(folder)
    _legs(spec, Framework.build(spec), folder / "p.h5", 3)


@pytest.fixture
def chain(tmp_path_factory, tmp_path):
    """A project file of three sealed legs of gA, each continuing the one
    before, and its path.

    The chain is surveyed once per suite run.  Each test gets its own copy of
    the file, read afresh, so a test that changes a record or the file
    changes only its copy.  The framework digest is the digest of the
    alignments' content, so the copy agrees with the ``framework`` fixture of
    the test.
    """
    folder = shared_folder(tmp_path_factory, "test_replay-chain", _write_chain)
    path = copy_of(folder / "p.h5", tmp_path / "p.h5")
    return Survey.load(path), path


def test_a_continued_leg_replays_from_its_parent(chain):
    project, _ = chain
    for leg in ("leg2", "leg3"):
        assert replay_record(project, leg, "gA").matches


def test_a_resumed_leg_told_as_ab_initio_does_not_replay(framework, chain):
    """The failure this guards against, with the leg's own budget.

    The second leg of a chain, resealed as a survey that started from nothing
    and made 1000 variations.  A survey from the seed that makes 1000
    variations does not end where this one did.
    """
    project, _ = chain
    second = project.run_by_label("leg2").surveys[0]
    forged = _told_as(framework, second, n_iters=1000)
    survey, run = _alone(framework, forged)
    assert survey.verify() == []
    assert not replay_record(survey, run, "gA").matches


def test_a_chain_told_as_one_survey_replays_only_because_it_equals_one(
        framework, chain):
    """The limit of what any digest or replay can show.

    Two legs of 1000 variations, resealed as one survey of 2000 from the seed.
    The engines continue a survey bit for bit, so an unbroken survey of 2000
    variations ends in exactly this state, and the replay agrees.  The claim
    about the outcome is true.  The claim about how it was made is not, and no
    replay can see the difference.  What the library refuses is to make such a
    record itself, and what it keeps is every leg: a file that holds the two
    legs shows the chain whatever another record says.
    """
    project, _ = chain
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


def test_a_leg_that_halted_replays_its_halt(synthetic_spec, framework, tmp_path):
    """The QD-score rule stops the replay at the checkpoint the record states."""
    project = _legs(synthetic_spec, framework, tmp_path / "p.h5", 1, params=HALTING)
    record = project.run_by_label("leg1").surveys[0]
    assert record.halted
    checkpoints = HALTING["n_iters"] // HALTING["checkpoint_every"]
    assert len(record.qd) < checkpoints
    assert replay_record(project, "leg1", "gA").matches


def test_a_leg_replays_its_landscape_and_tally(chain):
    """Leg 1 starts from the seed, and leg 2 from the state leg 1 ended in."""
    project, _ = chain
    for leg in ("leg1", "leg2"):
        replay = replay_record(project, leg, "gA")
        assert replay.matches
        assert replay.differs == ()
        assert replay.recorded == project.run_by_label(leg).surveys[0].state_digest


def test_a_resealed_tally_does_not_replay_and_says_so(framework, chain):
    project, _ = chain
    forged = _with_tally_changed(
        framework, project.run_by_label("leg1").surveys[0])
    survey, run = _alone(framework, forged)
    replay = replay_record(survey, run, "gA")
    assert not replay.matches
    assert replay.recorded_result == replay.replayed_result
    assert replay.differs == ("moves",)


def test_a_record_that_does_not_match_its_seal_is_not_replayed(chain):
    project, _ = chain
    project.run_by_label("leg1").surveys[0].n_iters = 5
    with pytest.raises(ProvenanceError):
        replay_record(project, "leg1", "gA")


def test_the_verify_command_passes_a_sound_file_and_its_replays(chain, capsys):
    from hifuku.cli import main
    _, path = chain
    with pytest.raises(SystemExit) as stop:
        main(["verify", str(path), "--replay", "leg1:gA",
              "--replay", "leg2:gA"])
    assert stop.value.code == 0
    out = capsys.readouterr().out
    assert "0 problems" in out
    assert out.count("ends in the recorded state") == 2


def test_the_verify_command_fails_a_changed_file(chain, capsys):
    import h5py

    from hifuku.cli import main
    _, path = chain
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


#: The length of each device leg.  A pass of 32 walkers of 8 steps makes 256
#: variations, and a checkpoint is DEVICE_PASSES_PER_CHECKPOINT (8) passes, or
#: 2048 variations.  A leg of 4096 is thus two whole checkpoints, so its replay
#: passes an interior checkpoint, and each checkpoint proposes every move kind.
#: A longer leg repeats the same comparison.  _assert_two_checkpoints_of_every_move
#: checks both conditions on the legs that the tests replay.
_DEVICE_LEG = 4096


def _assert_two_checkpoints_of_every_move(project, gene):
    """Each device leg holds at least two checkpoints of its own, and each of
    them proposes every move kind.

    A record carries the rows of its chain: the seed row, then one row a
    checkpoint, the rows of the legs before it first.
    """
    from hifuku.constants import MOVE_COUNTERS
    proposals = MOVE_COUNTERS.index("proposals")
    before = 1                                  # the seed row
    for leg in ("leg1", "leg2"):
        record = project.run_by_label(leg).surveys[0]
        assert record.gene == gene
        own = record.moves[before:]
        assert len(own) >= 2, (leg, len(own))
        assert (own[:, :, proposals] > 0).all(), (leg, own[:, :, proposals])
        before = len(record.moves)


@pytest.fixture(scope="module")
def device_project(tmp_path_factory):
    """Two sealed device legs of geneB through the file, and the framework."""
    return _device_legs(tmp_path_factory, "cuda", n_iters=_DEVICE_LEG)


@pytest.fixture(scope="module")
def wgsl_project(tmp_path_factory):
    """Two sealed WebGPU legs of geneB through the file, and the framework."""
    return _device_legs(tmp_path_factory, "wgsl", n_iters=_DEVICE_LEG)


def _wgsl_ok():
    from tests.wgsl_support import device_reason
    return device_reason() is None


@pytest.mark.skipif(not _wgsl_ok(), reason="needs a WebGPU device")
def test_a_wgsl_leg_replays_on_the_wgsl_engine(wgsl_project):
    """A record names the engine that wrote it, and a replay runs that one."""
    project, _ = wgsl_project
    assert project.run_by_label("leg1").surveys[0].engine == "wgsl"
    _assert_two_checkpoints_of_every_move(project, "geneB")
    assert replay_record(project, "leg1", "geneB").matches
    assert replay_record(project, "leg2", "geneB").matches


def _device_legs(tmp_path_factory, device, n_iters):
    from hifuku.framework import Framework, FrameworkSpec

    from tests.fixture_inputs import SYNTHETIC_2D as data
    genes = ("geneA", "geneB", "geneC")
    spec = FrameworkSpec(alignments={g: str(data / f"{g}.fasta") for g in genes},
                         charts=[genes], model="auto", min_occupancy=0.0,
                         metric="branch_score")
    framework = Framework.build(spec)
    params = dict(seed=0, force_full_run=True, logl_margin=50.0, n_walkers=32,
                  walk_steps=8, n_iters=n_iters)
    path = tmp_path_factory.mktemp(device) / "device.h5"
    survey = _legs(spec, framework, path, 2, params=params, gene="geneB", device=device)
    return survey, framework


@pytest.mark.skipif(not _CUDA_OK, reason="CUDA required")
def test_a_device_leg_replays(device_project):
    project, _ = device_project
    _assert_two_checkpoints_of_every_move(project, "geneB")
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
