"""A cloud is a named set of runs, and an ordination is built over one.

Once one file can hold two runs of a gene, "the cloud" stops naming anything: a
point is a gene, a chart and a niche, and two runs supply that identity with
different trees. Making the cloud an object rather than a phrase is what lets an
embedding say which points it describes, and keeps on saying it after the file
grows.

The rule these tests hold is that an operation which invalidates a stored
ordination is a defect. A cloud names its runs, so adding a run makes a wider
cloud possible without touching the narrower one.
"""
import h5py
import numpy as np
import pytest

from hifuku.survey_io import Cloud, Survey

from tests.conftest import make_record, make_run


# ---- the fetcher -----------------------------------------------------------

def test_the_default_cloud_spans_every_run(two_run_survey):
    """Called bare, it means everything here now, and stores that."""
    cloud = two_run_survey.cloud()
    assert set(cloud.run_ids) == {r.run_id for r in two_run_survey.runs}
    assert two_run_survey.clouds == [cloud]


def test_asking_twice_returns_the_same_cloud(two_run_survey):
    """It is a fetcher first and a factory second, so a notebook cell that
    reruns does not fill the file with copies of one cloud."""
    assert two_run_survey.cloud() is two_run_survey.cloud()
    assert len(two_run_survey.clouds) == 1


def test_a_cloud_can_span_a_chosen_pair_of_runs(three_run_survey):
    ids = [r.run_id for r in three_run_survey.runs[:2]]
    cloud = three_run_survey.cloud(ids)
    assert set(cloud.run_ids) == set(ids)
    assert len(three_run_survey.clouds) == 1


def test_a_narrow_cloud_and_a_wide_one_coexist(three_run_survey):
    """The wider cloud is a new object beside the narrow one, not a
    replacement."""
    narrow = three_run_survey.cloud(
        [r.run_id for r in three_run_survey.runs[:2]])
    wide = three_run_survey.cloud()
    assert narrow is not wide
    assert narrow.cloud_digest != wide.cloud_digest
    assert wide.n_points > narrow.n_points
    assert len(three_run_survey.clouds) == 2


def test_a_caller_can_name_a_cloud(two_run_survey):
    """A label makes h5ls readable; the digest is what identifies it."""
    cloud = two_run_survey.cloud(label="everything")
    assert cloud.label == "everything"
    assert two_run_survey.cloud() is cloud


def test_an_unnamed_cloud_is_named_after_its_runs(two_run_survey):
    """The default is derived rather than reserved, and it is readable.

    A reader should be able to see which work an embedding covers from the name
    alone, without opening the cloud.
    """
    assert two_run_survey.cloud().label == "first+second"


def test_a_cloud_over_many_runs_keeps_a_short_name(framework):
    """Joining every label would give a name nobody can read."""
    from hifuku.survey_io import Survey
    runs = [make_run(framework, f"pass{i}", [make_record(framework, "gA")],
                     when=f"2026-01-0{i}T00:00:00+00:00")
            for i in range(1, 6)]
    survey = Survey(framework=framework, runs=runs)
    assert survey.cloud().label == "pass1+pass2+pass3+2more"


def test_a_cloud_over_long_run_names_says_how_many_instead(framework):
    """Three long labels joined read as one long name rather than as three.

    Run labels are often chart labels, which are three gene names joined, so
    this is the ordinary case rather than a contrived one.
    """
    from hifuku.constants import CLOUD_LABEL_MAX_CHARS
    from hifuku.survey_io import Survey
    runs = [make_run(framework, f"capsid-polinto+rnapol{i}+vltf3",
                     [make_record(framework, "gA")],
                     when=f"2026-01-0{i}T00:00:00+00:00")
            for i in range(1, 4)]
    label = Survey(framework=framework, runs=runs).cloud().label
    assert len(label) <= CLOUD_LABEL_MAX_CHARS
    assert label.startswith("3-runs-")


def test_naming_a_run_that_is_not_here_raises(two_run_survey):
    with pytest.raises(KeyError, match="nosuchrun"):
        two_run_survey.cloud(["nosuchrun"])


# ---- what a cloud holds ----------------------------------------------------

def test_two_runs_of_one_gene_give_distinct_points(two_run_survey):
    """The run is part of a point's identity, or a duplicate would collapse."""
    cloud = two_run_survey.cloud()
    assert len(set(cloud.identity)) == len(cloud.identity)
    genes = [gene for _run, gene, _chart, _i, _j in cloud.identity]
    assert genes.count("gA") == 2


def test_the_points_come_back_in_the_cloud_s_order(two_run_survey):
    """An embedding's rows line up with this list and nothing else."""
    cloud = two_run_survey.cloud()
    points = two_run_survey.points(cloud)
    assert [(p.run_id, p.gene, p.chart, *p.key) for p in points] == \
        list(cloud.identity)
    assert cloud.n_points == len(points)


def test_the_points_of_a_narrow_cloud_leave_the_other_runs_out(
        three_run_survey):
    ids = [three_run_survey.runs[0].run_id]
    points = three_run_survey.points(three_run_survey.cloud(ids))
    assert {p.run_id for p in points} == set(ids)


# ---- the rule --------------------------------------------------------------

def test_adding_a_run_leaves_an_ordination_valid(two_run_survey, extra_run):
    """A cloud names its runs, so a wider file does not invalidate it.

    An operation that invalidated a stored ordination would be a defect: the
    embedding still describes exactly the points it was built over, and those
    points are still in the file.
    """
    survey = two_run_survey
    cloud = survey.cloud()
    survey.add_ordination(np.zeros((cloud.n_points, 2)), cloud=cloud,
                          label="tsne", method="t-SNE")
    survey.runs.append(extra_run)
    assert survey.ordination_matrix("tsne").shape == (cloud.n_points, 2)


def test_a_cloud_missing_one_of_its_runs_refuses(two_run_survey):
    """The one case that is a real error: the points are gone."""
    survey = two_run_survey
    cloud = survey.cloud()
    survey.add_ordination(np.zeros((cloud.n_points, 2)), cloud=cloud,
                          label="tsne", method="t-SNE")
    dropped = survey.runs.pop()
    with pytest.raises(ValueError, match="was built over"):
        survey.ordination_matrix("tsne")
    assert dropped.run_id in str(
        pytest.raises(ValueError, survey.ordination_matrix, "tsne").value)


def test_a_run_whose_contents_changed_refuses(two_run_survey, framework):
    """The niches are the same and the trees are not, so the rows no longer
    describe what they did."""
    survey = two_run_survey
    cloud = survey.cloud()
    survey.add_ordination(np.zeros((cloud.n_points, 2)), cloud=cloud,
                          label="tsne", method="t-SNE")
    survey.runs[0].surveys[0].result_digest = "0" * 64
    with pytest.raises(ValueError, match="was built over"):
        survey.ordination_matrix("tsne")


def test_an_ordination_names_its_cloud(two_run_survey):
    survey = two_run_survey
    cloud = survey.cloud(label="everything")
    survey.add_ordination(np.zeros((cloud.n_points, 2)), cloud=cloud,
                          label="tsne", method="t-SNE")
    assert survey.ordination("tsne").cloud == "everything"
    assert survey.ordination("tsne").cloud_digest == cloud.cloud_digest


def test_an_ordination_defaults_to_the_whole_file(two_run_survey):
    """The commonest case needs no ceremony, and still names a cloud."""
    survey = two_run_survey
    survey.add_ordination(np.zeros((len(survey.points()), 2)),
                          label="tsne", method="t-SNE")
    assert survey.ordination("tsne").cloud == survey.cloud().label


def test_an_embedding_of_the_wrong_length_is_refused(two_run_survey):
    with pytest.raises(ValueError, match="rows"):
        two_run_survey.add_ordination(np.zeros((3, 2)), label="a",
                                      method="mds")


# ---- the round trip --------------------------------------------------------

def test_the_points_keep_the_cloud_s_order_across_a_reload(tmp_path,
                                                           framework):
    """An embedding's rows must mean the same thing after the file is reopened.

    A file lists its runs in name order, so a survey built in another order is
    permuted when it is read back. The cloud digest sorts its identities and
    cannot see that, so nothing else catches a cloud whose points come back
    shuffled against the rows of the embedding built over them.
    """
    from hifuku.survey_io import Survey
    survey = Survey(framework=framework, runs=[
        make_run(framework, "zebra", [make_record(framework, "gA")]),
        make_run(framework, "apple", [make_record(framework, "gB")],
                 when="2026-02-02T00:00:00+00:00")])
    cloud = survey.cloud()
    before = [(p.run_id, p.gene) for p in survey.points(cloud)]
    survey.add_ordination(np.zeros((cloud.n_points, 2)), cloud=cloud,
                          label="mds", method="mds")
    path = tmp_path / "s.h5"
    survey.save(path)

    back = Survey.load(path)
    stored = back.cloud_by_label(cloud.label)
    after = [(p.run_id, p.gene) for p in back.points(stored)]
    assert after == before
    assert after == [(r, g) for r, g, _c, _i, _j in stored.identity]


def test_a_survey_holds_its_runs_in_one_order(framework):
    """Built in any order, a survey lists its runs the way a file does."""
    from hifuku.survey_io import Survey
    made = [make_run(framework, "zebra", [make_record(framework, "gA")]),
            make_run(framework, "apple", [make_record(framework, "gB")],
                     when="2026-02-02T00:00:00+00:00")]
    assert [r.label for r in Survey(framework=framework, runs=made).runs] == \
        [r.label for r in Survey(framework=framework,
                                 runs=made[::-1]).runs] == ["apple", "zebra"]


def test_a_cloud_round_trips_through_hdf5(tmp_path, two_run_survey):
    path = tmp_path / "s.h5"
    cloud = two_run_survey.cloud(label="everything")
    two_run_survey.save(path)
    back = Survey.load(path)
    assert [c.label for c in back.clouds] == ["everything"]
    stored = back.cloud(cloud.run_ids)
    assert stored.label == "everything"
    assert stored.cloud_digest == cloud.cloud_digest
    assert list(stored.identity) == list(cloud.identity)


def test_an_ordination_survives_the_round_trip_with_its_cloud(tmp_path,
                                                              two_run_survey):
    survey = two_run_survey
    cloud = survey.cloud(label="everything")
    X = np.arange(2 * cloud.n_points, dtype=float).reshape(-1, 2)
    survey.add_ordination(X, cloud=cloud, label="tsne", method="t-SNE")
    path = tmp_path / "s.h5"
    survey.save(path)

    back = Survey.load(path)
    assert back.ordination("tsne").cloud == "everything"
    assert np.allclose(back.ordination_matrix("tsne"), X)


def test_a_file_whose_ordination_lost_its_runs_still_opens(tmp_path,
                                                           two_run_survey):
    """Loading reports what the file holds; the check is at the point of use.

    A reader who wants to know what an old embedding covered should be able to
    open the file and look, rather than be refused at the door.
    """
    survey = two_run_survey
    cloud = survey.cloud()
    survey.add_ordination(np.zeros((cloud.n_points, 2)), cloud=cloud,
                          label="tsne", method="t-SNE")
    path = tmp_path / "s.h5"
    survey.save(path)
    with h5py.File(path, "a") as f:
        del f["runs"][sorted(f["runs"])[0]]

    back = Survey.load(path)                      # must not raise
    assert len(back.runs) == 1
    assert [o.label for o in back.ordinations] == ["tsne"]
    with pytest.raises(ValueError, match="was built over"):
        back.ordination_matrix("tsne")


def test_a_cloud_label_may_not_name_a_subgroup(two_run_survey):
    """A label names a group in the file."""
    with pytest.raises(ValueError, match="slash"):
        two_run_survey.cloud(label="a/b")
