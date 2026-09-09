"""Fixtures shared across the survey framework tests.

The alignments here are tiny and synthetic. They exist so that a framework can
be built in well under a second, which is what lets the tests that check
digests, file layout and merging run on every commit.

The runs are built by hand rather than surveyed. The container has to be
readable before anything can fill it, and two runs of one gene, which is the
case worth testing, are expensive to produce for real.
"""
import numpy as np
import pytest

from hifuku.archive import Elite, EliteArchive
from hifuku.framework import Framework, FrameworkSpec
from hifuku.survey_io import Run, Survey, SurveyRecord


@pytest.fixture
def synthetic_spec(tmp_path):
    """Three four-taxon alignments and one chart over them.

    The three differ in where the conserved block ends, so their trees differ
    and the chart they span is not degenerate.
    """
    rows = {
        "gA": ["EEEEFFFFPP", "EEEEFFFFPW", "EEEEFFFFWW", "EEEEFFWWWW"],
        "gB": ["EEFFFFPPPP", "EEFFFFPPWW", "EEFFFFWWWW", "EEFFWWWWWW"],
        "gC": ["EFFFFPPPPP", "EFFFFPPWWW", "EFFFFWWWWW", "EFFWWWWWWW"],
    }
    paths = {}
    for label, seqs in rows.items():
        p = tmp_path / f"{label}.faa"
        p.write_text("".join(f">t{i}\n{s}\n" for i, s in enumerate(seqs)))
        paths[label] = str(p)
    return FrameworkSpec(alignments=paths, charts=[("gA", "gB", "gC")],
                         model="lg", w=0.5, min_occupancy=0.0)


def make_archive(framework, tree, cell=0.02, keys=((0, 0),), logL=-100.0):
    tri = framework.charts[0].triangle
    arch = EliteArchive(cell=cell, origin=0.0, anchors=tri,
                        taxon_table=framework.taxon_table,
                        metric=tri.tree_metric)
    for offset, key in enumerate(keys):
        arch.place(key, Elite(logL=logL - offset, tree=tree, z=0.05))
    return arch


def make_record(framework, gene, *, cell=0.02, logL=-100.0, keys=((0, 0),),
                task="a" * 64, n_walkers=1, checkpoint_every=500,
                n_dropped=0, capacity=0):
    archive = make_archive(framework, framework.alignment(gene).nj_tree,
                           cell=cell, keys=keys, logL=logL)
    archive.n_dropped = n_dropped
    archive.capacity = capacity
    return SurveyRecord(
        gene=gene, archive=archive,
        chart=0, task_digest=task, history=np.zeros((2, 5)), converged=True,
        halt_iter=1, model="lg", n_iters=100, seed=0, device="cpu",
        n_walkers=n_walkers, checkpoint_every=checkpoint_every,
        wall_seconds=1.0, cpu_seconds=1.0)


def make_run(framework, label, records, when="2026-01-01T00:00:00+00:00"):
    return Run(label=label, surveys=records,
               provenance={"framework_digest": framework.digest(),
                           "host": "testhost", "started": when},
               timing={"total/wall": 2.0, "total/cpu": 2.0,
                       "started": when, "finished": when})


@pytest.fixture
def framework(synthetic_spec):
    return Framework.build(synthetic_spec)


@pytest.fixture
def two_run_survey(framework):
    """Two runs, each surveying two genes, and gA surveyed by both."""
    first = make_run(framework, "first",
                     [make_record(framework, "gA", task="a" * 64),
                      make_record(framework, "gB", task="b" * 64)])
    second = make_run(framework, "second",
                      [make_record(framework, "gA", task="a" * 64, logL=-90.0),
                       make_record(framework, "gC", task="c" * 64)],
                      when="2026-02-02T00:00:00+00:00")
    return Survey(framework=framework, runs=[first, second],
                  description="# note")


@pytest.fixture
def three_run_survey(two_run_survey, extra_run):
    two_run_survey.runs.append(extra_run)
    return two_run_survey


@pytest.fixture
def extra_run(framework):
    return make_run(framework, "third",
                    [make_record(framework, "gB", task="d" * 64)],
                    when="2026-03-03T00:00:00+00:00")


@pytest.fixture
def foreign_run(synthetic_spec):
    other = Framework.build(
        FrameworkSpec(**{**synthetic_spec.__dict__, "w": 0.25}))
    return make_run(other, "elsewhere", [make_record(other, "gA")])
