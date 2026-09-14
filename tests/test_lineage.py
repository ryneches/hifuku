"""An illumination that continues another records which one, and is checkable.

A survey can be stopped and carried on.  The illumination that carries one on
records the run it came from and the digest of what that run produced, and both
enter its task digest, so continuing from a given archive is a different
question from starting fresh and says which archive it was.

That makes a chain, and a chain is only worth recording if it can be checked.
These cover what a reader needs to trust one: that a chain of any depth reads
back, that changing what an illumination produced is noticed by everything
downstream of it, and that nothing upstream is disturbed.
"""
from __future__ import annotations

import numpy as np
import pytest

from conftest import make_archive, make_record, make_run

from hifuku.digest import AB_INITIO
from hifuku.survey_io import Survey


def _continuing(framework, gene, parent_run, *, logL=-100.0, keys=((0, 0),),
                task=None):
    """A record that continues ``gene`` as ``parent_run`` left it."""
    parent = next(r for r in parent_run.surveys if r.gene == gene)
    rec = make_record(framework, gene, logL=logL, keys=keys,
                      task=task or ("c" * 64))
    rec.parent = parent_run.run_id
    rec.parent_result = parent.result_digest
    return rec


@pytest.fixture
def chain(framework):
    """Four runs of one gene: one from nothing, then three continuations."""
    runs = []
    first = make_run(framework, "leg0", [make_record(framework, "gA")])
    first.surveys[0].stamp_result()
    runs.append(first)
    for depth in range(1, 4):
        rec = _continuing(framework, "gA", runs[-1],
                          logL=-100.0 + depth, keys=tuple(
                              (0, j) for j in range(depth + 1)),
                          task=f"{depth}" * 64)
        rec.stamp_result()
        runs.append(make_run(framework, f"leg{depth}", [rec],
                             when=f"2026-01-0{depth + 1}T00:00:00+00:00"))
    return Survey(framework=framework, runs=runs)


class TestAChainIsRecorded:

    def test_the_first_illumination_began_from_nothing(self, chain):
        assert chain.runs[0].surveys[0].parent == AB_INITIO
        assert chain.runs[0].surveys[0].parent_result == ""

    def test_each_later_one_names_the_run_it_continues(self, chain):
        for earlier, later in zip(chain.runs, chain.runs[1:]):
            assert later.surveys[0].parent == earlier.run_id

    def test_each_later_one_carries_the_digest_it_continued_from(self, chain):
        for earlier, later in zip(chain.runs, chain.runs[1:]):
            assert later.surveys[0].parent_result == \
                earlier.surveys[0].result_digest

    def test_a_chain_of_four_survives_the_file(self, tmp_path, chain):
        path = tmp_path / "chain.h5"
        chain.save(path)
        back = Survey.load(path)
        assert [r.surveys[0].parent for r in back.runs] == \
            [r.surveys[0].parent for r in chain.runs]
        assert [r.surveys[0].parent_result for r in back.runs] == \
            [r.surveys[0].parent_result for r in chain.runs]


class TestAnIntactChainChecks:

    def test_nothing_is_wrong_with_a_chain_nobody_touched(self, chain):
        assert chain.check_lineage() == []

    def test_a_file_holding_only_fresh_illuminations_checks(self,
                                                            two_run_survey):
        for run in two_run_survey.runs:
            for rec in run.surveys:
                rec.stamp_result()
        assert two_run_survey.check_lineage() == []

    def test_the_check_survives_the_file(self, tmp_path, chain):
        path = tmp_path / "chain.h5"
        chain.save(path)
        assert Survey.load(path).check_lineage() == []


class TestChangingWhatAnIlluminationFoundBreaksWhatFollows:
    """The point of carrying the parent's digest: a changed archive is noticed.

    An illumination's digest is what it found.  Changing what it found and
    stamping it again gives a different digest, and every illumination that
    recorded the old one is then continuing from something that no longer
    exists.
    """

    @staticmethod
    def _alter(record, framework):
        """Give an illumination a different archive, and re-stamp it."""
        record.archive = make_archive(framework,
                                      framework.alignment(record.gene).nj_tree,
                                      cell=0.02, keys=((5, 5),), logL=-42.0)
        record.stamp_result()

    def test_altering_the_first_invalidates_the_whole_chain(self, chain,
                                                            framework):
        self._alter(chain.runs[0].surveys[0], framework)
        broken = chain.check_lineage()
        # Every continuation is downstream of the change, and the illumination
        # that was altered began from nothing so is not itself in question.
        assert {b.gene for b in broken} == {"gA"}
        assert {b.run for b in broken} == {r.label for r in chain.runs[1:]}

    def test_altering_the_middle_invalidates_only_what_follows(self, chain,
                                                              framework):
        self._alter(chain.runs[1].surveys[0], framework)
        broken = {b.run for b in chain.check_lineage()}
        assert broken == {"leg2", "leg3"}
        assert "leg0" not in broken and "leg1" not in broken

    def test_the_link_that_broke_is_named_as_broken(self, chain, framework):
        self._alter(chain.runs[1].surveys[0], framework)
        by_run = {b.run: b for b in chain.check_lineage()}
        assert by_run["leg2"].reason == "changed"
        # Further down the chain the recorded link still matches its parent, so
        # the fault is inherited rather than local.  A reader chasing a problem
        # needs to be sent to where it started.
        assert by_run["leg3"].reason == "ancestor"

    def test_altering_the_last_breaks_nothing(self, chain, framework):
        self._alter(chain.runs[3].surveys[0], framework)
        assert chain.check_lineage() == []

    def test_a_break_is_found_after_the_file_round_trip(self, tmp_path, chain,
                                                        framework):
        self._alter(chain.runs[1].surveys[0], framework)
        path = tmp_path / "broken.h5"
        chain.save(path)
        assert {b.run for b in Survey.load(path).check_lineage()} == \
            {"leg2", "leg3"}


class TestAMissingParentIsNotASilentOne:

    def test_a_chain_whose_first_run_is_gone_reports_it(self, chain):
        chain.runs.pop(0)
        broken = chain.check_lineage()
        assert {b.run for b in broken} == {"leg1", "leg2", "leg3"}
        assert next(b for b in broken if b.run == "leg1").reason == "missing"

    def test_the_rest_of_the_chain_is_inherited_not_missing(self, chain):
        chain.runs.pop(0)
        by_run = {b.run: b for b in chain.check_lineage()}
        assert by_run["leg2"].reason == "ancestor"
        assert by_run["leg3"].reason == "ancestor"


class TestTheParentEntersTheQuestionAndNotTheAnswer:
    """Where the lineage is hashed, and where it deliberately is not.

    Continuing from a given archive is a different question from starting
    fresh, so the parent enters the task digest.  What a survey found is what
    it found however it got there, so the parent stays out of the result
    digest: that is what lets a reader see two illuminations land on the same
    elites and recognize it.
    """

    def _digest(self, framework, **kw):
        from hifuku.digest import task_digest
        from hifuku.params import ArchiveParams
        return task_digest(
            framework_digest=framework.digest(),
            anchors=[(a, framework.alignment(a).alignment_sha256)
                     for a in framework.charts[0].anchors],
            gene=("gA", framework.alignment("gA").alignment_sha256),
            model=framework.model, metric_w=framework.metric_w,
            params=ArchiveParams(cell=0.02), **kw)

    def test_a_continuation_asks_a_different_question(self, framework):
        assert self._digest(framework) != self._digest(
            framework, parent="run-1", parent_result="d" * 64)

    def test_continuing_from_a_different_archive_asks_another(self, framework):
        assert self._digest(framework, parent="run-1",
                            parent_result="d" * 64) != \
            self._digest(framework, parent="run-1", parent_result="e" * 64)

    def test_a_fresh_task_hashes_as_it_always_did(self, framework):
        """An illumination that starts from nothing keeps the digest it had.

        The parent is left out of the payload entirely when there is none, so
        adding lineage does not restate every task already recorded.
        """
        assert self._digest(framework) == self._digest(framework,
                                                       parent=AB_INITIO,
                                                       parent_result="")

    def test_two_illuminations_that_found_the_same_thing_still_match(
            self, framework):
        fresh = make_record(framework, "gA")
        continued = make_record(framework, "gA")
        continued.parent = "some-run"
        continued.parent_result = "f" * 64
        assert fresh.stamp_result() == continued.stamp_result()


class TestAResumeReachesTheSamePlaceByEveryRoute:
    """Three ways to run a host survey of a given length, and one answer.

    Straight through; stopped and carried on in memory; stopped, written to a
    file, read back, and carried on.  A survey that gives three answers to that
    is a survey whose result depends on when somebody interrupted it.

    This holds on the host engine, whose archive is the state its walk reads: a
    pass draws a parent out of the archive, so filling the archive in canonical
    form puts an unbroken run on the same trees a resumed one finds.  The device
    engine walks a pool of its own and reaches the same place by its two resume
    routes but not by the third.  See
    :class:`TestOnTheDeviceAResumeContinuesRatherThanReplays`.
    """

    @pytest.fixture
    def three_ways(self, synthetic_spec, framework, tmp_path):
        from dataclasses import replace

        from hifuku.batch import Batch, WorkSpec
        from hifuku.driver import run_survey
        from hifuku.survey_io import Run, Survey, SurveyRecord, SurveyRun

        batch = Batch(framework=synthetic_spec, label="leg",
                      work=[WorkSpec(chart=0, genes=["gA"])],
                      params=dict(cell=0.05, seed=0, force_full_run=True,
                                  logl_margin=50.0, n_iters=2000))
        run = SurveyRun.prepare(batch, framework, device="cpu")
        task = run.tasks[0]
        ctx = run.context(task)
        backend, base = run.backend, run.params
        half = replace(base, n_iters=1000)

        whole = run_survey(backend, ctx, base, monitor=False)
        first = run_survey(backend, ctx, half, monitor=False)
        in_memory = run_survey(backend, ctx, half, monitor=False,
                               resume=first.snapshot)

        rec = SurveyRecord(gene="gA", archive=first.archive, chart=0,
                           history=first.history, model="lg",
                           n_walkers=int(first.params.n_walkers),
                           checkpoint_every=int(first.params.checkpoint_every),
                           device="cpu", snapshot=first.snapshot)
        rec.stamp_result()
        path = tmp_path / "leg.h5"
        Survey(framework=framework,
               runs=[Run(label="leg", surveys=[rec])]).save(path)
        reloaded = Survey.load(path).runs[0].surveys[0].snapshot
        from_disk = run_survey(backend, ctx, half, monitor=False,
                               resume=reloaded)
        return whole, in_memory, from_disk

    def test_the_survey_actually_found_something(self, three_ways):
        whole, _, _ = three_ways
        assert whole.archive.n_filled > 1

    def test_carrying_on_in_memory_lands_where_never_stopping_does(
            self, three_ways):
        whole, in_memory, _ = three_ways
        assert set(in_memory.archive.keys) == set(whole.archive.keys)

    def test_carrying_on_from_a_file_lands_there_too(self, three_ways):
        whole, _, from_disk = three_ways
        assert set(from_disk.archive.keys) == set(whole.archive.keys)

    def test_every_route_agrees_on_every_elite(self, three_ways):
        whole, in_memory, from_disk = three_ways
        for key in whole.archive.keys:
            assert in_memory.archive.elites[key].logL == \
                whole.archive.elites[key].logL
            assert from_disk.archive.elites[key].logL == \
                whole.archive.elites[key].logL

    def test_every_route_agrees_on_the_history(self, three_ways):
        whole, in_memory, from_disk = three_ways
        assert np.allclose(in_memory.history, whole.history, equal_nan=True)
        assert np.allclose(from_disk.history, whole.history, equal_nan=True)


_CUDA_OK = False
try:                                    # pragma: no cover - depends on the host
    from numba import cuda as _cuda
    _CUDA_OK = _cuda.is_available()
except Exception:                       # pragma: no cover
    _CUDA_OK = False

cuda_required = pytest.mark.skipif(not _CUDA_OK, reason="CUDA required")


@cuda_required
class TestOnTheDeviceAResumeContinuesRatherThanReplays:
    """What carrying a survey on gives on the device, and what it does not.

    The host engine's archive is the state its walk reads: a pass draws a parent
    out of it and moves that tree.  So putting an archive into canonical form as
    it is filled puts the trees an unbroken host run walks from into canonical
    form too, and a host resume replays an unbroken host run exactly.  The
    tests above cover that.

    The device keeps its own pool of packed trees and mirrors it into a host
    archive only when the survey finishes.  A walk rewires nodes in the pool and
    never renumbers them, because renumbering after every move would cost a
    traversal per move, and that numbering never leaves the device.  A resume
    can only restore what was stored, which is canonical, so a continued device
    survey walks from trees numbered as the file holds them rather than as the
    pool had them.

    It is therefore a continuation and not a replay.  It draws its parents from
    the archive the earlier leg found, with the random state that leg ended on,
    which is a survey of the same landscape carried on from the same place.
    What these tests hold it to is that it is reproducible: one snapshot gives
    one answer, and reading the snapshot back from a file changes nothing.
    """

    @pytest.fixture
    def device_legs(self, synthetic_spec, framework, tmp_path):
        from dataclasses import replace

        from hifuku.batch import Batch, WorkSpec
        from hifuku.driver import run_survey
        from hifuku.survey_io import SurveyRun

        batch = Batch(framework=synthetic_spec, label="leg",
                      work=[WorkSpec(chart=0, genes=["gA"])],
                      params=dict(cell=0.05, seed=0, force_full_run=True,
                                  logl_margin=50.0))
        run = SurveyRun.prepare(batch, framework, device="cuda")
        ctx = run.context(run.tasks[0])
        # The device sizes its own walker count and cadence against the memory
        # it holds, so the shape is not decided until the engine has fitted it.
        from hifuku.driver import _resolve_cell
        base = run.backend.fit(ctx, _resolve_cell(ctx, run.params))
        # Whole checkpoints, so a leg is a round number of them.
        step = base.passes_per_checkpoint * base.variations_per_pass
        half = replace(base, n_iters=2 * step)
        first = run_survey(run.backend, ctx, half, monitor=False)
        return run, ctx, half, first, framework, tmp_path

    @staticmethod
    def _answer(result):
        return (set(result.archive.keys),
                round(float(result.archive.best_logL()), 6))

    def test_the_device_survey_found_something_to_carry_on(self, device_legs):
        first = device_legs[3]
        assert first.archive.n_filled > 1

    def test_one_snapshot_gives_one_answer(self, device_legs):
        from hifuku.driver import run_survey

        run, ctx, half, first, _fw, _tmp = device_legs
        once = run_survey(run.backend, ctx, half, monitor=False,
                          resume=first.snapshot)
        again = run_survey(run.backend, ctx, half, monitor=False,
                           resume=first.snapshot)
        assert self._answer(once) == self._answer(again)

    def test_the_file_changes_nothing_about_where_it_goes(self, device_legs):
        """The case the host engine also holds: a snapshot survives storage.

        A device archive is written as newick like any other, so this is what
        says the renumbering on the way back out recovers what was put in.
        """
        from hifuku.driver import run_survey
        from hifuku.survey_io import Run, Survey, SurveyRecord

        run, ctx, half, first, framework, tmp = device_legs
        in_memory = run_survey(run.backend, ctx, half, monitor=False,
                               resume=first.snapshot)

        rec = SurveyRecord(gene="gA", archive=first.archive, chart=0,
                           history=first.history, model="lg",
                           n_walkers=int(first.params.n_walkers),
                           checkpoint_every=int(first.params.checkpoint_every),
                           device="cuda", snapshot=first.snapshot)
        rec.stamp_result()
        path = tmp / "device-leg.h5"
        Survey(framework=framework,
               runs=[Run(label="leg", surveys=[rec])]).save(path)
        from_disk = run_survey(
            run.backend, ctx, half, monitor=False,
            resume=Survey.load(path).runs[0].surveys[0].snapshot)
        assert self._answer(from_disk) == self._answer(in_memory)
