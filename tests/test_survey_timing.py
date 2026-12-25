"""A survey records what it cost to run.

Reconstructing a run's cost afterwards means reading file modification times and
hoping nothing touched them, which says only how long the whole command took and
nothing about where the time went. A survey that carries its own timing answers
both, and answers them years later.

Three numbers per gene surveyed, and the same three for the run as a whole:

    wall     seconds of elapsed time
    cpu      seconds the process spent on a processor, user and system
    device   seconds between the first and last device call, on a device run

Wall against cpu separates the two ways a survey spends time. A run that keeps a
processor busy for as long as it runs is held up by the host. A run whose cpu
time falls well below its wall time waits on something else.
"""
from __future__ import annotations


import numpy as np
import pytest

from hifuku.batch import Batch, WorkSpec
from hifuku.framework import Framework, FrameworkSpec
from hifuku.survey_io import Survey

from tests.fixture_inputs import SYNTHETIC_2D as _SYNTH  # noqa: E402
from tests.scheduling import shared_object

pytestmark = pytest.mark.skipif(not (_SYNTH / "geneA.fasta").exists(),
                                reason="synthetic dataset absent")


def _timed_survey():
    pool = {g: str(_SYNTH / f"gene{g}.fasta") for g in ("A", "B", "C")}
    spec = FrameworkSpec(alignments=pool, charts=[("A", "B", "C")],
                         model="jc69", w=0.5, min_occupancy=0.0,
                         metric="branch_score")
    batch = Batch(framework=spec, label="timed",
                  work=[WorkSpec(chart=0, genes=["A", "B"])],
                  # The tests read the timing fields, not the amount of
                  # work, so a short survey serves.
                  params={"cell": 0.125, "n_iters": 1000, "seed": 0,
                          "halt": False},
                  gpu_params={})
    return Survey.run(batch, Framework.build(spec), device="cpu")


@pytest.fixture
def survey(tmp_path_factory):
    """A survey of two genes, run once per suite run; each test gets its own
    copy."""
    return shared_object(tmp_path_factory, "test_survey_timing-survey", _timed_survey)


class TestEachGeneRecordsItsCost:

    def test_every_record_carries_a_wall_time(self, survey):
        for _run, rec in survey.records():
            assert rec.wall_seconds > 0.0, rec.gene

    def test_every_record_carries_a_cpu_time(self, survey):
        for _run, rec in survey.records():
            assert rec.cpu_seconds > 0.0, rec.gene

    def test_a_host_run_spends_no_time_on_a_device(self, survey):
        for _run, rec in survey.records():
            assert rec.device_seconds == 0.0, rec.gene


class TestTheRunRecordsItsOwnTotal:

    def test_the_total_wall_time_covers_the_genes(self, survey):
        per_gene = sum(rec.wall_seconds for _run, rec in survey.records())
        assert survey.wall_seconds >= per_gene * 0.99

    def test_the_total_is_not_wildly_above_the_genes(self, survey):
        """Writing the file sits outside the per-gene times.

        Building the charts sits outside the run altogether: it is the
        framework's cost, paid once however many batches run inside it.
        """
        per_gene = sum(rec.wall_seconds for _run, rec in survey.records())
        assert survey.wall_seconds < per_gene + 600.0

    def test_the_start_and_finish_are_recorded(self, survey):
        assert survey.started and survey.finished
        assert survey.started <= survey.finished


class TestTheTimingSurvivesTheFile:

    def test_a_saved_survey_reads_back_its_timing(self, survey, tmp_path):
        path = tmp_path / "timed.h5"
        survey.save(path, device="cpu")
        loaded = Survey.load(path)
        assert loaded.wall_seconds == pytest.approx(survey.wall_seconds, rel=1e-6)
        assert loaded.cpu_seconds == pytest.approx(survey.cpu_seconds, rel=1e-6)
        for (_r0, got), (_r1, want) in zip(loaded.records(), survey.records()):
            assert got.wall_seconds == pytest.approx(want.wall_seconds, rel=1e-6)
            assert got.cpu_seconds == pytest.approx(want.cpu_seconds, rel=1e-6)

    def test_a_survey_with_no_runs_still_reports_the_build(self, survey):
        """A framework nobody has surveyed in still cost something to build."""
        bare = Survey(framework=survey.framework)
        assert bare.wall_seconds == 0.0
        assert bare.started == ""
        assert "framework/prepare/trees" in bare.timing_report()

    def test_the_report_names_the_build_apart_from_the_surveys(self, survey):
        """Building the charts is paid once and surveying is paid per batch.

        Adding the two would hide that, so the report names them separately.
        """
        report = survey.timing_report()
        assert "framework/prepare/trees" in report
        assert "survey/" in report

    def test_the_timing_of_two_runs_adds_up(self, survey):
        """A file holding several runs reports what they cost together."""
        doubled = Survey(framework=survey.framework,
                         runs=list(survey.runs) * 2)
        assert doubled.wall_seconds == pytest.approx(
            2.0 * survey.wall_seconds, rel=1e-9)


class TestTheRateIsReadable:

    def test_the_survey_reports_variations_per_second(self, survey):
        """The number the run is judged on, from the numbers it records."""
        rate = survey.variations_per_second()
        assert rate > 0.0
