"""Run one stored leg of a survey again, and compare where it ends.

A seal binds a record's inputs, its start state and its end state together. It
cannot show that the end state follows from the other two, because anyone with
the library can seal any end state.  A replay shows it.  The engines continue a
survey bit for bit, so a leg run again from its parent's stored state, or from
the seed when it has no parent, ends in the state digest it recorded or the
record is false.

A leg of a chain replays from the stored end state of its parent, and not from
the seed.  So every leg of a long survey is a short replay, which is what the
checkpoints are kept for.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

from hifuku.digest import AB_INITIO


@dataclass(frozen=True)
class Replay:
    """What a replay of one record found.

    Attributes
    ----------
    recorded : str
        The state digest the record holds.
    replayed : str
        The state digest the replay ended in.
    recorded_result, replayed_result : str
        The result digests of the two, which cover the elites alone.  When the
        states differ and these agree, the elites were reproduced and something
        else was not.
    differs : tuple of str
        Which of ``"landscape"``, ``"moves"`` and ``"qd"`` the replay did not
        reproduce.  Empty when all that the record holds agree, or when the
        record holds none of them.
    """

    recorded: str
    replayed: str
    recorded_result: str
    replayed_result: str
    differs: tuple = ()

    @property
    def matches(self) -> bool:
        """True when the replay ended in the recorded state."""
        return self.recorded == self.replayed


def _find_run(survey, run):
    """A run given as itself, its id or its label."""
    if not isinstance(run, str):
        return run
    try:
        return survey.run_by_id(run)
    except KeyError:
        return survey.run_by_label(run)


def replay_record(survey, run, gene: str, chart: int = 0, *,
                  backend=None) -> Replay:
    """Run the survey of ``gene`` in ``run`` again and compare its end state.

    Parameters
    ----------
    survey : Survey
        The survey that holds the record and, for a continuation, its parent.
    run : Run or str
        The run, or its id or label.
    gene : str
        The gene the record surveyed.
    chart : int
        The chart the record surveyed on.
    backend : optional
        The engine to replay on.  Defaults to the engine the record names,
        with the device parameters it records.  A device record of schema 13
        or earlier replays with
        :attr:`~hifuku.params.GpuParams.legacy_binning` set, the niche binning
        it was written with.  A backend given here is used as it is.

    Raises
    ------
    ProvenanceError
        The record does not match its seal, or its parent is not the record
        it names.  A replay of such a record would say nothing.
    """
    from hifuku.batch import SurveyTask
    from hifuku.driver import run_survey
    from hifuku.params import ArchiveParams
    from hifuku.seal import (ProvenanceError, archive_digest, archive_state,
                             record_problems)
    from hifuku.survey_io import (
        _ORIGIN_BINNING_VERSION, SurveyRun, _resolve_backend)

    run = _find_run(survey, run)
    record = run.record(gene, chart)
    problems = record_problems(record, survey.framework)
    if problems:
        raise ProvenanceError("a record that does not match its seal is not "
                              "replayed:\n  " + "\n  ".join(problems))
    resume = None
    if record.parent != AB_INITIO:
        parent = survey.run_by_id(record.parent).record(gene, chart)
        if parent.seal != record.parent_seal:
            raise ProvenanceError(
                f"the record of {gene!r} names parent seal "
                f"{record.parent_seal[:12]!r}, and run {record.parent[:12]!r} "
                f"holds seal {parent.seal[:12]!r}")
        resume = parent.snapshot

    if backend is None:
        device = "cpu" if record.engine == "cpu" else "cuda"
        gpu_params = dict(record.gpu_params)
        if (device == "cuda"
                and record.schema_version < _ORIGIN_BINNING_VERSION):
            gpu_params["legacy_binning"] = True
        backend = _resolve_backend(device, gpu_params)
    params = ArchiveParams.from_record(record.params, record.schema_version)
    session = SurveyRun(None, survey.framework, record.device, backend, params,
                        tasks=[])
    task = SurveyTask(chart=chart, gene=gene, digest=record.task_digest,
                      parent=record.parent, parent_seal=record.parent_seal)
    result = run_survey(backend, session.context(task), params, monitor=False,
                        resume=resume)
    # A record from a file of version 11 holds no landscape and no tally, and
    # its state digest covers neither, so its replay is digested the same way.
    # A record of version 12 or earlier holds no QD-score rows, and its state
    # digest does not cover them, so its replay is digested without them.
    held = record.landscape is not None
    held_qd = getattr(record, "qd", None) is not None
    differs = ()
    if held:
        differs = tuple(
            name for name, ours, theirs in (
                ("landscape", record.landscape, result.landscape),
                ("moves", record.moves, result.moves))
            if not _same(ours, theirs))
    if held_qd and not _same(record.qd, result.qd):
        differs += ("qd",)
    snapshot = result.snapshot
    if not held and snapshot is not None:
        snapshot = dataclasses.replace(snapshot, moves_total=None)
    return Replay(
        recorded=record.state_digest,
        replayed=archive_state(
            result.archive, result.history, snapshot,
            landscape=result.landscape if held else None,
            moves=result.moves if held else None,
            qd=result.qd if held_qd else None),
        recorded_result=record.result_digest,
        replayed_result=archive_digest(result.archive),
        differs=differs)


def _same(recorded, replayed) -> bool:
    """True when two arrays agree in shape and in every bit, NaN included."""
    import numpy as np

    if replayed is None:
        return False
    a, b = np.asarray(recorded), np.asarray(replayed)
    return a.shape == b.shape and np.array_equal(a, b, equal_nan=True)
