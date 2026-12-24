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

from tests.conftest import make_archive, make_record, make_run
from tests.scheduling import shared_object

from hifuku.digest import AB_INITIO
from hifuku.survey_io import Survey


@pytest.fixture
def chain(framework):
    """Four runs of one gene: one from nothing, then three continuations."""
    runs = [make_run(framework, "leg0", [make_record(framework, "gA")])]
    for depth in range(1, 4):
        rec = make_record(framework, "gA", logL=-100.0 + depth,
                          keys=tuple((0, j) for j in range(depth + 1)),
                          task=f"{depth}" * 64, parent_run=runs[-1])
        runs.append(make_run(framework, f"leg{depth}", [rec],
                             when=f"2026-01-0{depth + 1}T00:00:00+00:00"))
    return Survey(framework=framework, runs=runs)


def _by_leg(survey):
    """The runs of a chain in the order they were made, not by name."""
    return sorted(survey.runs, key=lambda r: r.label)


class TestAChainIsRecorded:

    def test_the_first_illumination_began_from_nothing(self, chain):
        first = _by_leg(chain)[0].surveys[0]
        assert first.parent == AB_INITIO
        assert first.parent_seal == ""
        assert first.start_state == ""

    def test_each_later_one_names_the_run_it_continues(self, chain):
        legs = _by_leg(chain)
        for earlier, later in zip(legs, legs[1:]):
            assert later.surveys[0].parent == earlier.run_id

    def test_each_later_one_names_the_seal_it_continued_from(self, chain):
        legs = _by_leg(chain)
        for earlier, later in zip(legs, legs[1:]):
            assert later.surveys[0].parent_seal == earlier.surveys[0].seal

    def test_each_later_one_started_from_the_state_its_parent_ended_in(
            self, chain):
        legs = _by_leg(chain)
        for earlier, later in zip(legs, legs[1:]):
            assert later.surveys[0].start_state == \
                earlier.surveys[0].state_digest

    def test_a_chain_of_four_survives_the_file(self, tmp_path, chain):
        path = tmp_path / "chain.h5"
        chain.save(path)
        back = Survey.load(path)
        assert [r.surveys[0].parent for r in back.runs] == \
            [r.surveys[0].parent for r in chain.runs]
        assert [r.surveys[0].parent_seal for r in back.runs] == \
            [r.surveys[0].parent_seal for r in chain.runs]
        assert [r.surveys[0].seal for r in back.runs] == \
            [r.surveys[0].seal for r in chain.runs]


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
    """The point of carrying the parent's seal: a changed archive is noticed.

    A record's seal covers what it found.  Changing what it found and sealing
    it again gives a different seal, and every record that named the old one
    is then continuing from something that no longer exists.  That holds even
    for a change made with the library's own sealing, and a run id computed
    again to match, which is the most a forger can do without the hash.
    """

    @staticmethod
    def _alter(run, framework, *, new_id=True):
        """Give a run's illumination a different archive, and reseal it.

        With ``new_id`` the run id is computed again as well, so the run
        matches its id and the file accepts it.  The child then names a run
        that is not there.  Without it, the child finds the run and a seal that
        is not the one it named.
        """
        from hifuku.seal import seal_record
        record = run.surveys[0]
        record.archive = make_archive(framework,
                                      framework.alignment(record.gene).nj_tree,
                                      cell=0.02, keys=((5, 5),), logL=-42.0)
        record.result_digest = ""
        seal_record(record, framework)
        if new_id:
            run.run_id = run.expected_id()

    def test_altering_the_first_invalidates_the_whole_chain(self, chain,
                                                            framework):
        self._alter(chain.runs[0], framework)
        broken = chain.check_lineage()
        # Every continuation is downstream of the change, and the illumination
        # that was altered began from nothing so is not itself in question.
        assert {b.gene for b in broken} == {"gA"}
        assert {b.run for b in broken} == {r.label for r in chain.runs[1:]}

    def test_altering_the_middle_invalidates_only_what_follows(self, chain,
                                                              framework):
        self._alter(chain.runs[1], framework)
        broken = {b.run for b in chain.check_lineage()}
        assert broken == {"leg2", "leg3"}
        assert "leg0" not in broken and "leg1" not in broken

    def test_a_run_given_a_new_id_leaves_its_child_without_a_parent(
            self, chain, framework):
        self._alter(chain.runs[1], framework)
        by_run = {b.run: b for b in chain.check_lineage()}
        assert by_run["leg2"].reason == "missing"
        assert by_run["leg3"].reason == "ancestor"

    def test_the_link_that_broke_is_named_as_broken(self, chain, framework):
        self._alter(chain.runs[1], framework, new_id=False)
        by_run = {b.run: b for b in chain.check_lineage()}
        assert by_run["leg2"].reason == "changed"
        # Further down the chain the recorded link still matches its parent, so
        # the fault is inherited rather than local.  A reader chasing a problem
        # needs to be sent to where it started.
        assert by_run["leg3"].reason == "ancestor"

    def test_altering_the_last_breaks_nothing(self, chain, framework):
        self._alter(chain.runs[3], framework)
        assert chain.check_lineage() == []

    def test_a_break_is_found_after_the_file_round_trip(self, tmp_path, chain,
                                                        framework):
        self._alter(chain.runs[1], framework)
        path = tmp_path / "broken.h5"
        chain.save(path)
        assert {b.run for b in Survey.load(path).check_lineage()} == \
            {"leg2", "leg3"}

    def test_verify_names_the_broken_link_and_the_stale_id(self, chain,
                                                           framework):
        self._alter(chain.runs[1], framework, new_id=False)
        problems = chain.verify()
        assert any("leg2" in p and "changed" in p for p in problems)
        assert any("leg1" in p and "its id does not match" in p
                   for p in problems)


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
        from hifuku.params import DIGESTED_FIELDS, ArchiveParams
        return task_digest(
            framework_digest=framework.digest(),
            anchors=[(a, framework.alignment(a).alignment_sha256)
                     for a in framework.charts[0].anchors],
            gene=("gA", framework.alignment("gA").alignment_sha256),
            model=framework.model, metric_w=framework.metric_w,
            params=ArchiveParams(cell=0.02), digested=DIGESTED_FIELDS,
            **kw)

    def test_a_continuation_asks_a_different_question(self, framework):
        assert self._digest(framework) != self._digest(
            framework, parent="run-1", parent_seal="d" * 64)

    def test_continuing_from_a_different_state_asks_another(self, framework):
        assert self._digest(framework, parent="run-1",
                            parent_seal="d" * 64) != \
            self._digest(framework, parent="run-1", parent_seal="e" * 64)

    def test_a_fresh_task_hashes_as_it_always_did(self, framework):
        """An illumination that starts from nothing keeps the digest it had.

        The parent is left out of the payload entirely when there is none, so
        adding lineage does not restate every task already recorded.
        """
        assert self._digest(framework) == self._digest(framework,
                                                       parent=AB_INITIO,
                                                       parent_seal="")

    def test_two_illuminations_that_found_the_same_thing_still_match(
            self, framework):
        fresh = make_record(framework, "gA")
        continued = make_record(
            framework, "gA",
            parent_run=make_run(framework, "leg0",
                                [make_record(framework, "gA")]))
        assert fresh.result_digest == continued.result_digest
        assert fresh.seal != continued.seal


class TestAResumeReachesTheSamePlaceByEveryRoute:
    """Three ways to run a host survey of a given length, and one answer.

    Straight through; stopped and carried on in memory; stopped, written to a
    file, read back, and carried on.  A survey that gives three answers to that
    is a survey whose result depends on when somebody interrupted it.

    This holds on the host engine because its archive is the state its walk
    reads: a pass draws a parent out of the archive, so filling the archive in
    canonical form puts an unbroken run on the same trees a resumed one finds.
    The device engine walks a pool of its own, and holds the same three routes
    to one answer by writing that pool in canonical form.  See
    :class:`TestOnTheDeviceAResumeReachesTheSamePlaceByEveryRoute`.
    """

    @pytest.fixture
    def three_ways(self, tmp_path_factory):
        """The three surveys, run once per suite run; each test gets its own
        copy."""
        return shared_object(tmp_path_factory, "test_lineage-host-three_ways",
                             lambda: self._three_ways(tmp_path_factory))

    @staticmethod
    def _three_ways(tmp_path_factory):
        from dataclasses import replace

        from hifuku.batch import Batch, WorkSpec
        from hifuku.driver import run_survey
        from hifuku.framework import Framework
        from hifuku.survey_io import SurveyRun

        from tests.conftest import four_taxon_spec

        folder = tmp_path_factory.mktemp("host-three-ways")
        synthetic_spec = four_taxon_spec(folder)
        framework = Framework.build(synthetic_spec)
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
        _, from_disk = _two_sealed_legs(
            synthetic_spec, framework, "gA", {**batch.params, "n_iters": 1000},
            "cpu", folder / "legs.h5")
        return whole, in_memory, from_disk

    def test_the_second_leg_started_where_the_first_ended(
            self, synthetic_spec, framework, tmp_path):
        first, second = _two_sealed_legs(
            synthetic_spec, framework, "gA",
            dict(cell=0.05, seed=0, force_full_run=True, logl_margin=50.0,
                 n_iters=1000), "cpu", tmp_path / "legs.h5")
        assert second.start_state == first.state_digest
        assert second.parent_seal == first.seal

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

    def test_every_route_agrees_on_every_tree(self, three_ways):
        _assert_same_trees(*three_ways)

    def test_every_route_agrees_on_the_history_exactly(self, three_ways):
        _assert_same_history(*three_ways)

    def test_every_route_ends_in_the_same_random_state(self, three_ways):
        _assert_same_random_state(*three_ways)

    def test_every_route_keeps_the_same_parent_list(self, three_ways):
        _assert_same_parent_list(*three_ways)

    def test_every_route_records_the_same_landscape_and_tally(
            self, three_ways):
        _assert_same_landscape_and_tally(*three_ways)


def _two_sealed_legs(spec, framework, gene, params, device, path):
    """Survey ``gene`` in two legs through the file, as a project does.

    The first leg is surveyed, sealed and written.  The second is a batch that
    names the first as the run it resumes, and is read from the file.  Returns
    both records.
    """
    from hifuku.batch import Batch, WorkSpec
    from hifuku.survey_io import Survey, SurveyRun

    first_batch = Batch(framework=spec, label="leg1",
                        work=[WorkSpec(chart=0, genes=[gene])], params=params)
    run = SurveyRun.prepare(first_batch, framework, device=device)
    run.execute(run.tasks[0], monitor=False)
    Survey(framework=framework, runs=[run.finish()]).save(path)

    project = Survey.load(path)
    second_batch = Batch(framework=spec, label="leg2",
                         work=[WorkSpec(chart=0, genes=[gene], resume="leg1")],
                         params=params)
    run = SurveyRun.prepare(second_batch, framework, device=device,
                            survey=project)
    second = run.execute(run.tasks[0], monitor=False)
    project.append_run(path, run.finish())
    return project.run_by_label("leg1").surveys[0], second


# A replay of one leg is the only check that an outcome follows from its inputs,
# and a replay compares every bit of the end state.  These helpers ask the three
# routes for that exactness, not for a tolerance.

def _trees_digest(result):
    """The result digest of a survey: every niche, tree and log-likelihood."""
    from hifuku.digest import result_digest
    arch = result.archive
    keys = sorted(arch.keys)
    return result_digest(niche_ij=keys,
                         newicks=[arch.newick_at(k) for k in keys],
                         logL=[arch.elites[k].logL for k in keys])


def _assert_same_trees(whole, *others):
    for other in others:
        assert _trees_digest(other) == _trees_digest(whole)


def _assert_same_history(whole, *others):
    for other in others:
        assert np.array_equal(other.history, whole.history, equal_nan=True)


def _assert_same_random_state(whole, *others):
    for other in others:
        assert other.snapshot.rng["host"] == whole.snapshot.rng["host"]
        if "device" in whole.snapshot.rng:
            assert np.array_equal(other.snapshot.rng["device"],
                                  whole.snapshot.rng["device"])


def _assert_same_parent_list(whole, *others):
    for other in others:
        assert np.array_equal(np.asarray(other.snapshot.keys),
                              np.asarray(whole.snapshot.keys))
        assert other.snapshot.variations == whole.snapshot.variations
        assert other.snapshot.cp_new == whole.snapshot.cp_new
        assert other.snapshot.cp_gain == whole.snapshot.cp_gain


def _assert_same_landscape_and_tally(whole, *others):
    assert whole.moves[1:].sum() > 0
    for other in others:
        assert np.array_equal(other.landscape, whole.landscape,
                              equal_nan=True)
        assert np.array_equal(other.moves, whole.moves)
        assert np.array_equal(other.snapshot.moves_total,
                              whole.snapshot.moves_total)


_CUDA_OK = False
try:                                    # pragma: no cover - depends on the host
    from numba import cuda as _cuda
    _CUDA_OK = _cuda.is_available()
except Exception:                       # pragma: no cover
    _CUDA_OK = False

cuda_required = pytest.mark.skipif(not _CUDA_OK, reason="CUDA required")


@cuda_required
class TestOnTheDeviceAResumeReachesTheSamePlaceByEveryRoute:
    """The three routes of the host test, on the device engine.

    The device keeps its own pool of packed trees and mirrors it into a host
    archive only when the survey finishes.  A walk rewires nodes and never
    renumbers them, and a walk picks a node by drawing an index, so a tree
    numbered two ways walks two ways.  A resume can only restore the canonical
    numbering a file holds.  The kernel therefore writes every candidate in
    canonical form, and the pool an unbroken run walks from is numbered as the
    pool a resumed run rebuilds.

    Four taxa leave almost no room for two numberings of one tree to differ, so
    this runs on the eight-taxon synthetic set.  There, a pool in the numbering
    a walk leaves made a resumed survey find 34 niches where an unbroken one
    found 32.
    """

    @pytest.fixture
    def three_ways(self, tmp_path_factory):
        """The three surveys, run once per suite run; each test gets its own
        copy."""
        return shared_object(tmp_path_factory, "test_lineage-device-three_ways",
                             lambda: self._three_ways(tmp_path_factory))

    @staticmethod
    def _three_ways(tmp_path_factory):
        from dataclasses import replace

        from hifuku.batch import Batch, WorkSpec
        from hifuku.driver import _resolve_cell, run_survey
        from hifuku.framework import Framework, FrameworkSpec
        from hifuku.survey_io import Run, Survey, SurveyRecord, SurveyRun

        from tests.fixture_inputs import SYNTHETIC_2D as data
        genes = ("geneA", "geneB", "geneC")
        spec = FrameworkSpec(
            alignments={g: str(data / f"{g}.fasta") for g in genes},
            charts=[genes], model="auto", min_occupancy=0.0)
        framework = Framework.build(spec)
        batch = Batch(framework=spec, label="leg",
                      work=[WorkSpec(chart=0, genes=["geneB"])],
                      params=dict(seed=0, force_full_run=True, logl_margin=50.0,
                                  n_walkers=32, walk_steps=8))
        run = SurveyRun.prepare(batch, framework, device="cuda")
        ctx = run.context(run.tasks[0])
        backend = run.backend
        # Whole checkpoints, so a leg is a round number of them.
        base = backend.fit(ctx, _resolve_cell(ctx, run.params))
        step = base.passes_per_checkpoint * base.variations_per_pass
        half = replace(base, n_iters=20 * step)

        whole = run_survey(backend, ctx, replace(base, n_iters=40 * step),
                           monitor=False)
        first = run_survey(backend, ctx, half, monitor=False)
        in_memory = run_survey(backend, ctx, half, monitor=False,
                               resume=first.snapshot)

        _, from_disk = _two_sealed_legs(
            spec, framework, "geneB",
            {**batch.params, "n_iters": 20 * step,
             "checkpoint_every": base.checkpoint_every},
            "cuda", tmp_path_factory.mktemp("device") / "legs.h5")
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

    def test_every_route_agrees_on_every_tree(self, three_ways):
        _assert_same_trees(*three_ways)

    def test_every_route_agrees_on_the_history_exactly(self, three_ways):
        _assert_same_history(*three_ways)

    def test_every_route_ends_in_the_same_random_state(self, three_ways):
        _assert_same_random_state(*three_ways)

    def test_every_route_keeps_the_same_parent_list(self, three_ways):
        _assert_same_parent_list(*three_ways)

    def test_every_route_records_the_same_landscape_and_tally(
            self, three_ways):
        _assert_same_landscape_and_tally(*three_ways)
