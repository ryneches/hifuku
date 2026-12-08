"""Merging survey files that share a framework.

Work done at different times, on different machines, ends up in different files.
Merging is what puts it back together, and the framework digest is what says the
pieces belong together at all.

Nothing is deduplicated. Two runs of one gene are two answers to one question,
or two questions, and choosing between them is a research question rather than
something to automate away. The merge reports and the reader decides.
"""
import h5py
import numpy as np
import pytest

from hifuku.merge import check_frameworks, duplicate_report, merge
from hifuku.survey_io import Survey

from tests.conftest import make_record, make_run


@pytest.fixture
def two_files(tmp_path, framework):
    """Two files, one run each, over one framework."""
    a = tmp_path / "a.h5"
    b = tmp_path / "b.h5"
    first = make_run(framework, "first",
                     [make_record(framework, "gA", task="a" * 64),
                      make_record(framework, "gB", task="b" * 64)])
    second = make_run(framework, "second",
                      [make_record(framework, "gA", task="a" * 64, logL=-90.0),
                       make_record(framework, "gC", task="c" * 64)],
                      when="2026-02-02T00:00:00+00:00")
    Survey(framework=framework, runs=[first]).save(a)
    Survey(framework=framework, runs=[second]).save(b)
    return a, b


@pytest.fixture
def foreign_file(tmp_path, synthetic_spec):
    from hifuku.framework import Framework, FrameworkSpec
    other = Framework.build(
        FrameworkSpec(**{**synthetic_spec.__dict__, "w": 0.25}))
    path = tmp_path / "c.h5"
    Survey(framework=other,
           runs=[make_run(other, "elsewhere",
                          [make_record(other, "gA")])]).save(path)
    return path


# ---- the framework check ---------------------------------------------------

def test_merging_files_from_one_framework_keeps_every_run(tmp_path, two_files):
    a, b = two_files
    out = tmp_path / "merged.h5"
    merge([a, b], out)
    index = Survey.load(out).index()
    assert len(index) == 4
    assert len(set(index["run"])) == 2


def test_merging_across_frameworks_refuses_and_says_why(tmp_path, two_files,
                                                        foreign_file):
    a, _b = two_files
    with pytest.raises(ValueError, match="different coordinates"):
        merge([a, foreign_file], tmp_path / "no.h5")


def test_the_refusal_names_the_files(tmp_path, two_files, foreign_file):
    """Two hex strings do not tell a user which file to look at."""
    a, _b = two_files
    with pytest.raises(ValueError) as exc:
        check_frameworks([a, foreign_file])
    assert str(a) in str(exc.value) and str(foreign_file) in str(exc.value)


def test_checking_one_file_returns_its_framework(two_files, framework):
    a, _b = two_files
    assert check_frameworks([a]).digest() == framework.digest()


# ---- the merged file stands alone ------------------------------------------

def test_a_merged_file_still_reads_when_its_sources_are_gone(tmp_path,
                                                             two_files):
    """The reason the format is one file.

    A survey is moved between institutions, restored from a backup that missed
    a directory, and handed on as a single file. A merge that pointed at its
    sources would fail silently at each of those, with a missing key rather
    than an error a reader can act on.
    """
    a, b = two_files
    out = tmp_path / "merged.h5"
    merge([a, b], out)
    a.unlink()
    b.unlink()
    survey = Survey.load(out)
    assert len(survey.index()) == 4
    assert survey.runs[0].surveys[0].archive.n_filled > 0
    # The trees are here too, not only the metadata.
    assert survey.points()[0].tree is not None


def test_a_linked_merge_says_it_is_not_self_contained(tmp_path, two_files):
    """Opt-in, and recorded, so a later reader is not misled by a whole-looking
    file."""
    a, b = two_files
    out = tmp_path / "linked.h5"
    merge([a, b], out, link=True)
    with h5py.File(out, "r") as f:
        assert f.attrs["self_contained"] == False        # noqa: E712
    assert len(Survey.load(out).index()) == 4


def test_a_linked_merge_loses_its_runs_when_a_source_moves(tmp_path,
                                                           two_files):
    """What the opt-in costs, stated as a test rather than as a warning."""
    a, b = two_files
    out = tmp_path / "linked.h5"
    merge([a, b], out, link=True)
    a.unlink()
    with pytest.raises((KeyError, OSError)):
        Survey.load(out)


def test_a_merged_file_is_named(tmp_path, two_files):
    """A merged file is a project like any other, so it carries a name.

    Without one, everything downstream selects it by its path.
    """
    a, b = two_files
    out = tmp_path / "merged.h5"
    merge([a, b], out)
    assert Survey.load(out).label == "merged"

    named = tmp_path / "other.h5"
    merge([a, b], named, label="ncldv-cores", description="ten markers")
    survey = Survey.load(named)
    assert survey.label == "ncldv-cores"
    assert survey.description == "ten markers"


def test_merging_one_file_twice_refuses(tmp_path, two_files):
    a, _b = two_files
    with pytest.raises(ValueError, match="run named"):
        merge([a, a], tmp_path / "no.h5")


# ---- clouds and ordinations ------------------------------------------------

def test_a_merge_keeps_the_clouds_and_their_ordinations(tmp_path, framework):
    """A merge widens what a file can hold; it does not spoil what it held.

    Each source cloud names its own runs, all of which are in the merged file,
    so every embedding built before the merge still reads.
    """
    a, b = tmp_path / "a.h5", tmp_path / "b.h5"
    for path, label in ((a, "first"), (b, "second")):
        survey = Survey(framework=framework, runs=[make_run(
            framework, label, [make_record(framework, "gA")],
            when=f"2026-0{1 if label == 'first' else 2}-01T00:00:00+00:00")])
        cloud = survey.cloud(label=f"tsne-{label}")
        survey.add_ordination(np.zeros((cloud.n_points, 2)), cloud=cloud,
                              label=f"tsne-{label}", method="t-SNE")
        survey.save(path)

    out = tmp_path / "merged.h5"
    merge([a, b], out)
    merged = Survey.load(out)
    assert {c.label for c in merged.clouds} == {"tsne-first", "tsne-second"}
    assert {o.label for o in merged.ordinations} == {"tsne-first",
                                                     "tsne-second"}
    assert merged.ordination_matrix("tsne-first").shape[0] > 0
    assert merged.ordination_matrix("tsne-second").shape[0] > 0


def test_the_merged_cloud_is_made_on_request_and_is_new(tmp_path, two_files):
    """The wider cloud is a new object beside the narrow ones, not a
    replacement for them."""
    a, b = two_files
    out = tmp_path / "merged.h5"
    merge([a, b], out)
    merged = Survey.load(out)
    wide = merged.cloud()
    assert len(wide.run_ids) == 2
    assert len(merged.clouds) == 1          # the sources stored none


def test_a_cloud_label_that_appears_in_both_sources_raises(tmp_path,
                                                           framework):
    """Two clouds of different runs cannot share one name."""
    a, b = tmp_path / "a.h5", tmp_path / "b.h5"
    for path, label, when in ((a, "first", "2026-01-01T00:00:00+00:00"),
                              (b, "second", "2026-02-02T00:00:00+00:00")):
        survey = Survey(framework=framework, runs=[make_run(
            framework, label, [make_record(framework, "gA")], when=when)])
        survey.cloud(label="everything")
        survey.save(path)
    with pytest.raises(ValueError, match="everything"):
        merge([a, b], tmp_path / "no.h5")


# ---- the duplicate report --------------------------------------------------

def test_the_report_separates_the_three_kinds_of_duplicate(tmp_path,
                                                           framework):
    """The middle case is the one worth a researcher's attention."""
    same = make_record(framework, "gA", task="a" * 64)
    again = make_record(framework, "gA", task="a" * 64)
    differs = make_record(framework, "gA", task="a" * 64, logL=-90.0)
    other = make_record(framework, "gA", task="z" * 64)
    survey = Survey(framework=framework, runs=[
        make_run(framework, "one", [same]),
        make_run(framework, "two", [again],
                 when="2026-02-02T00:00:00+00:00"),
        make_run(framework, "three", [differs],
                 when="2026-03-03T00:00:00+00:00"),
        make_run(framework, "four", [other],
                 when="2026-04-04T00:00:00+00:00"),
    ])
    report = duplicate_report(survey.index())
    assert "same task, same result" in report
    assert "same task, different result" in report
    assert "different questions" in report


def test_the_report_shows_what_a_reader_needs_to_judge(tmp_path, two_files):
    a, b = two_files
    out = tmp_path / "merged.h5"
    merge([a, b], out)
    report = duplicate_report(Survey.load(out).index())
    for column in ("n_filled", "best_logL", "device", "wall_seconds"):
        assert column in report
    assert "gA" in report


def test_a_survey_with_nothing_repeated_says_so(framework):
    survey = Survey(framework=framework, runs=[make_run(
        framework, "one", [make_record(framework, "gA")])])
    assert "no gene was surveyed twice" in duplicate_report(survey.index())
