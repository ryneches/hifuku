"""A survey file holds one framework and the work done inside it.

The runs here are built by hand rather than surveyed, because the container has
to be readable before anything can fill it, and because two runs of one gene are
the case worth testing and are expensive to produce for real.
"""
import h5py
import numpy as np
import pytest

from hifuku.archive import Elite, EliteArchive
from hifuku.framework import Framework
from hifuku.survey_io import Run, Survey, SurveyRecord, _SCHEMA_VERSION


def _archive(framework, tree, cell=0.02, keys=((0, 0),), logL=-100.0):
    tri = framework.charts[0].triangle
    arch = EliteArchive(cell=cell, origin=0.0, anchors=tri,
                        taxon_table=framework.taxon_table,
                        metric=tri.tree_metric)
    for offset, key in enumerate(keys):
        arch.place(key, Elite(logL=logL - offset, tree=tree, z=0.05))
    return arch


def _record(framework, gene, *, cell=0.02, logL=-100.0, keys=((0, 0),),
            task="a" * 64):
    return SurveyRecord(
        gene=gene, archive=_archive(framework, framework.alignment(gene).nj_tree,
                                    cell=cell, keys=keys, logL=logL),
        chart=0, task_digest=task, history=np.zeros((2, 5)), converged=True,
        halt_iter=1, model="lg", n_iters=100, seed=0, device="cpu",
        wall_seconds=1.0, cpu_seconds=1.0)


def _run(framework, label, records, when="2026-01-01T00:00:00+00:00"):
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
    first = _run(framework, "first",
                 [_record(framework, "gA", task="a" * 64),
                  _record(framework, "gB", task="b" * 64)])
    second = _run(framework, "second",
                  [_record(framework, "gA", task="a" * 64, logL=-90.0),
                   _record(framework, "gC", task="c" * 64)],
                  when="2026-02-02T00:00:00+00:00")
    return Survey(framework=framework, runs=[first, second],
                  description="# note")


@pytest.fixture
def extra_run(framework):
    return _run(framework, "third", [_record(framework, "gB", task="d" * 64)],
                when="2026-03-03T00:00:00+00:00")


@pytest.fixture
def foreign_run(synthetic_spec):
    from hifuku.framework import FrameworkSpec
    other = Framework.build(
        FrameworkSpec(**{**synthetic_spec.__dict__, "w": 0.25}))
    return _run(other, "elsewhere", [_record(other, "gA")])


def test_the_index_is_one_sortable_table(tmp_path, two_run_survey):
    """A researcher reads metadata without opening a payload."""
    path = tmp_path / "s.h5"
    two_run_survey.save(path)
    index = Survey.load(path).index()
    assert index.dtype.names[:4] == ("run", "label", "chart", "gene")
    assert len(index) == 4
    order = np.argsort(index["best_logL"])
    assert index["best_logL"][order[0]] <= index["best_logL"][order[-1]]


def test_two_runs_of_one_gene_are_both_kept(tmp_path, two_run_survey):
    """Choosing between them is the reader's question, not the file's."""
    path = tmp_path / "s.h5"
    two_run_survey.save(path)
    index = Survey.load(path).index()
    genes = [g.decode() if isinstance(g, bytes) else g for g in index["gene"]]
    assert genes.count("gA") == 2


def test_one_question_two_answers_is_visible_in_the_index(tmp_path,
                                                          two_run_survey):
    """The case worth a researcher's attention, read straight off the table."""
    path = tmp_path / "s.h5"
    two_run_survey.save(path)
    index = Survey.load(path).index()
    rows = index[index["task_digest"] == b"a" * 64]
    assert len(rows) == 2
    assert len(set(rows["result_digest"])) == 2


def test_asking_for_a_gene_two_runs_hold_raises(two_run_survey):
    """Picking one for the caller is the choice this design refuses to make."""
    with pytest.raises(ValueError, match="2 runs surveyed"):
        two_run_survey.archive("gA")
    assert two_run_survey.archive("gA", run="first").best_logL() == -100.0
    assert two_run_survey.archive("gA", run="second").best_logL() == -90.0


def test_the_tree_dataset_is_compressed(tmp_path, two_run_survey):
    """Newick compresses by roughly ten to one, which decides whether a
    GTDB-scale file fits anywhere."""
    path = tmp_path / "s.h5"
    two_run_survey.save(path)
    with h5py.File(path, "r") as f:
        run = f["runs"][list(f["runs"])[0]]
        survey = run["surveys"][list(run["surveys"])[0]]
        assert survey["tree"].compression == "gzip"


def test_a_framework_stands_alone_in_a_file(tmp_path, framework):
    """A project file starts with a framework and no runs, and reads back.

    This is the first step of the cluster workflow: build once, copy to each
    node, survey there. A reader that finds no runs has a framework nobody has
    surveyed in yet, not a damaged file.
    """
    path = tmp_path / "project.h5"
    Survey(framework=framework).save(path)
    back = Survey.load(path)
    assert back.runs == []
    assert len(back.index()) == 0
    assert back.framework.digest() == framework.digest()


def test_a_run_is_appended_without_rewriting_the_payloads(tmp_path,
                                                          two_run_survey,
                                                          extra_run):
    """A file filled in over time cannot be rewritten to add one gene."""
    path = tmp_path / "s.h5"
    two_run_survey.save(path)
    with h5py.File(path, "r") as f:
        first = sorted(f["runs"])[0]
        before = _bytes(f[f"runs/{first}"].attrs["run_id"])
    two_run_survey.append_run(path, extra_run)
    reloaded = Survey.load(path)
    assert len(reloaded.runs) == 3
    assert len(reloaded.index()) == 5
    with h5py.File(path, "r") as f:
        assert _bytes(f[f"runs/{first}"].attrs["run_id"]) == before


def test_appending_a_run_from_another_framework_refuses(tmp_path,
                                                        two_run_survey,
                                                        foreign_run):
    """The check the framework digest exists to make."""
    path = tmp_path / "s.h5"
    two_run_survey.save(path)
    with pytest.raises(ValueError, match="different coordinates"):
        two_run_survey.append_run(path, foreign_run)


def test_appending_one_run_twice_refuses(tmp_path, two_run_survey, extra_run):
    """A run identifies itself, so the same one twice is a mistake."""
    path = tmp_path / "s.h5"
    two_run_survey.save(path)
    two_run_survey.append_run(path, extra_run)
    with pytest.raises(ValueError, match="already holds a run"):
        two_run_survey.append_run(path, extra_run)


def test_a_sketch_run_and_a_deep_run_share_a_framework(tmp_path, framework):
    """The reason the niche size is a run parameter.

    Two runs at different resolutions describe one coordinate system and belong
    in one file, and the index says which is which.
    """
    sketch = _run(framework, "sketch",
                  [_record(framework, "gA", cell=0.05, task="e" * 64)])
    deep = _run(framework, "deep",
                [_record(framework, "gA", cell=0.01, task="f" * 64)],
                when="2026-02-02T00:00:00+00:00")
    path = tmp_path / "s.h5"
    Survey(framework=framework, runs=[sketch, deep]).save(path)
    index = Survey.load(path).index()
    assert sorted(index["cell"]) == [0.01, 0.05]
    assert len(set(index["task_digest"])) == 2


def test_the_records_survive_the_round_trip(tmp_path, two_run_survey):
    path = tmp_path / "s.h5"
    two_run_survey.save(path)
    back = Survey.load(path)
    for (_r0, before), (_r1, after) in zip(two_run_survey.records(),
                                           back.records()):
        assert after.gene == before.gene
        assert after.chart == before.chart
        assert after.task_digest == before.task_digest
        assert after.result_digest == before.result_digest
        assert after.cell == before.cell
        assert after.model == before.model
        assert after.archive.n_filled == before.archive.n_filled
        assert after.wall_seconds == pytest.approx(before.wall_seconds)


def test_a_run_id_follows_the_framework_the_work_and_the_provenance(framework):
    """A run separated from its file still says where it belongs."""
    a = _run(framework, "x", [_record(framework, "gA")])
    b = _run(framework, "x", [_record(framework, "gA")])
    c = _run(framework, "x", [_record(framework, "gA")],
             when="2026-09-09T00:00:00+00:00")
    assert a.run_id == b.run_id
    assert a.run_id != c.run_id
    assert a.framework_digest == framework.digest()


def test_an_older_schema_is_refused_by_number(tmp_path, two_run_survey):
    path = tmp_path / "s.h5"
    two_run_survey.save(path)
    with h5py.File(path, "a") as f:
        f.attrs["schema_version"] = 5
    with pytest.raises(ValueError, match="unsupported schema_version 5"):
        Survey.load(path)


def test_the_cloud_names_the_run_each_point_came_from(two_run_survey):
    """Two runs of one gene fill the same niches with different trees."""
    identity = two_run_survey.cloud_identity()
    assert len(set(identity)) == len(identity)
    assert {p.run_id for p in two_run_survey.cloud()} == \
        {r.run_id for r in two_run_survey.runs}


def test_the_frame_carries_the_run(two_run_survey):
    frame = two_run_survey.frame()
    assert "run" in frame.columns
    assert frame["run"].nunique() == 2


def test_the_schema_version_is_written(tmp_path, two_run_survey):
    path = tmp_path / "s.h5"
    two_run_survey.save(path)
    with h5py.File(path, "r") as f:
        assert int(f.attrs["schema_version"]) == _SCHEMA_VERSION
        assert bool(f.attrs["self_contained"]) is True


def _bytes(value):
    return value.encode() if isinstance(value, str) else value
