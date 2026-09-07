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

from pathlib import Path

import numpy as np
import pytest

from hifuku.survey_io import ChartSpec, Survey, SurveyPlan

_SYNTH = Path(__file__).resolve().parents[1] / "datasets" / "synthetic_2d"

pytestmark = pytest.mark.skipif(not (_SYNTH / "geneA.fasta").exists(),
                                reason="synthetic dataset absent")


@pytest.fixture(scope="module")
def survey():
    pool = {g: str(_SYNTH / f"gene{g}.fasta") for g in ("A", "B", "C")}
    plan = SurveyPlan(
        sequence_alignments=pool,
        charts=[ChartSpec(anchors=("A", "B", "C"), genes=["A", "B"])],
        model="jc69",
        params={"cell": 0.125, "n_iters": 3000, "seed": 0, "converge": False})
    return Survey.run(plan, device="cpu")


class TestEachGeneRecordsItsCost:

    def test_every_record_carries_a_wall_time(self, survey):
        for chart in survey.charts:
            for rec in chart.surveys:
                assert rec.wall_seconds > 0.0, rec.gene

    def test_every_record_carries_a_cpu_time(self, survey):
        for chart in survey.charts:
            for rec in chart.surveys:
                assert rec.cpu_seconds > 0.0, rec.gene

    def test_a_host_run_spends_no_time_on_a_device(self, survey):
        for chart in survey.charts:
            for rec in chart.surveys:
                assert rec.device_seconds == 0.0, rec.gene


class TestTheRunRecordsItsOwnTotal:

    def test_the_total_wall_time_covers_the_genes(self, survey):
        per_gene = sum(rec.wall_seconds
                       for chart in survey.charts for rec in chart.surveys)
        assert survey.wall_seconds >= per_gene * 0.99

    def test_the_total_is_not_wildly_above_the_genes(self, survey):
        """Preparation and writing sit outside the per-gene times."""
        per_gene = sum(rec.wall_seconds
                       for chart in survey.charts for rec in chart.surveys)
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
        for got, want in zip(loaded.charts[0].surveys, survey.charts[0].surveys):
            assert got.wall_seconds == pytest.approx(want.wall_seconds, rel=1e-6)
            assert got.cpu_seconds == pytest.approx(want.cpu_seconds, rel=1e-6)

    def test_a_file_written_before_timing_existed_still_loads(self, survey,
                                                              tmp_path):
        """An older survey carries no timing, and reads back as zero."""
        import h5py
        path = tmp_path / "untimed.h5"
        survey.save(path, device="cpu")
        with h5py.File(path, "r+") as f:
            del f["timing"]
        loaded = Survey.load(path)
        assert loaded.wall_seconds == 0.0
        assert loaded.started == ""
        assert "carries no timing" in loaded.timing_report()


class TestTheRateIsReadable:

    def test_the_survey_reports_variations_per_second(self, survey):
        """The number the run is judged on, from the numbers it records."""
        rate = survey.variations_per_second()
        assert rate > 0.0
