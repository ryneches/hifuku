"""A survey file holds one framework and the work done inside it.

The runs come from ``conftest.py``, built by hand rather than surveyed: the
container has to be readable before anything can fill it, and two runs of one
gene, which is the case worth testing, are expensive to produce for real.
"""
from pathlib import Path

import h5py
import numpy as np
import polars as pl
import pytest

from hifuku.survey_io import Survey, _SCHEMA_VERSION

from tests.conftest import make_record, make_run


def test_the_index_is_one_sortable_table(tmp_path, two_run_survey):
    """A researcher reads metadata without opening a payload."""
    path = tmp_path / "s.h5"
    two_run_survey.save(path)
    index = Survey.load(path).index()
    assert index.columns[:5] == ["run", "label", "chart", "chart_label",
                                 "gene"]
    assert index.height == 4
    assert index.sort("best_logL")["best_logL"].is_sorted()


def test_the_index_carries_the_names_a_reader_selects_by(tmp_path,
                                                         two_run_survey):
    """A run and a chart are picked out by name, not by digest or position."""
    path = tmp_path / "s.h5"
    two_run_survey.save(path)
    index = Survey.load(path).index()
    assert set(index["label"]) == {"first", "second"}
    assert set(index["chart_label"]) == {"gA+gB+gC"}


def test_the_index_is_a_dataframe_a_reader_can_filter(tmp_path,
                                                      two_run_survey):
    """Selecting one run's work is one expression, and the text is text.

    The stored table holds bytes, because that is what HDF5 stores. Handing
    those to a reader would make every question about a label start with a
    decode.
    """
    path = tmp_path / "s.h5"
    two_run_survey.save(path)
    index = Survey.load(path).index()
    assert index.filter(pl.col("label") == "first").height == 2
    assert index["label"].dtype == pl.Utf8
    assert index["task_digest"].dtype == pl.Utf8


def test_a_survey_is_named_after_its_file(tmp_path, framework):
    """Everything gets a name, so nothing has to be selected by a digest."""
    path = tmp_path / "archaea-markers.h5"
    survey = Survey(framework=framework,
                    runs=[make_run(framework, "", [make_record(framework,
                                                               "gA")])])
    survey.save(path)
    assert survey.label == "archaea-markers"
    back = Survey.load(path)
    assert back.label == "archaea-markers"
    # A run given no label of its own falls back to the project's.
    assert back.runs[0].label == "archaea-markers"


def test_a_given_label_wins_over_the_derived_one(tmp_path, framework):
    path = tmp_path / "out.h5"
    survey = Survey(framework=framework, label="ncldv-cores",
                    runs=[make_run(framework, "pass1",
                                   [make_record(framework, "gA")])])
    survey.save(path)
    back = Survey.load(path)
    assert back.label == "ncldv-cores"
    assert back.runs[0].label == "pass1"


def test_renaming_a_chart_does_not_move_anything(synthetic_spec):
    """A label is a name, so the coordinates it names are unchanged by it."""
    from hifuku.framework import Framework, FrameworkSpec
    plain = Framework.build(synthetic_spec)
    named = Framework.build(FrameworkSpec(
        **{**synthetic_spec.__dict__, "chart_labels": ["the-good-one"]}))
    assert plain.charts[0].label == "gA+gB+gC"
    assert named.charts[0].label == "the-good-one"
    assert plain.digest() == named.digest()


def test_a_chart_is_reached_by_label_or_by_position(framework):
    assert framework.chart("gA+gB+gC") is framework.charts[0]
    assert framework.chart(0) is framework.charts[0]
    assert framework.chart_index("gA+gB+gC") == 0
    with pytest.raises(KeyError, match="nosuchchart"):
        framework.chart("nosuchchart")


def test_a_run_is_reached_by_label(two_run_survey):
    assert two_run_survey.run_by_label("first").label == "first"
    with pytest.raises(KeyError, match="nosuchrun"):
        two_run_survey.run_by_label("nosuchrun")


def test_two_runs_sharing_a_label_raise_when_selected(framework):
    """Two people on two machines may pick the same word."""
    survey = Survey(framework=framework, runs=[
        make_run(framework, "pass1", [make_record(framework, "gA")]),
        make_run(framework, "pass1", [make_record(framework, "gB")],
                 when="2026-05-05T00:00:00+00:00")])
    with pytest.raises(ValueError, match="2 runs are labelled"):
        survey.run_by_label("pass1")
    # The id is what separates them, so it is what a caller falls back to.
    wanted = next(r for r in survey.runs if r.surveys[0].gene == "gA")
    assert survey.run_by_id(wanted.run_id).surveys[0].gene == "gA"


def test_two_runs_of_one_gene_are_both_kept(tmp_path, two_run_survey):
    """Choosing between them is the reader's question, not the file's."""
    path = tmp_path / "s.h5"
    two_run_survey.save(path)
    index = Survey.load(path).index()
    assert index.filter(pl.col("gene") == "gA").height == 2


def test_one_question_two_answers_is_visible_in_the_index(tmp_path,
                                                          two_run_survey):
    """The case worth a researcher's attention, read straight off the table."""
    path = tmp_path / "s.h5"
    two_run_survey.save(path)
    index = Survey.load(path).index()
    question = two_run_survey.runs[0].record("gA").task_digest
    rows = index.filter(pl.col("task_digest") == question)
    assert rows.height == 2
    assert rows["result_digest"].n_unique() == 2


def test_asking_for_a_gene_two_runs_hold_raises(two_run_survey):
    """Picking one for the caller is the choice this design refuses to make."""
    with pytest.raises(ValueError, match="2 runs surveyed"):
        two_run_survey.archive("gA")
    assert two_run_survey.archive("gA", run="first").best_logL() == -100.0
    assert two_run_survey.archive("gA", run="second").best_logL() == -90.0


def test_the_tree_dataset_is_compressed(tmp_path, two_run_survey):
    """Newick compresses by roughly ten to one, which decides whether a
    large survey fits anywhere."""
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
    sketch = make_run(framework, "sketch",
                      [make_record(framework, "gA", cell=0.05, task="e" * 64)])
    deep = make_run(framework, "deep",
                    [make_record(framework, "gA", cell=0.01, task="f" * 64)],
                when="2026-02-02T00:00:00+00:00")
    path = tmp_path / "s.h5"
    Survey(framework=framework, runs=[sketch, deep]).save(path)
    index = Survey.load(path).index()
    assert sorted(index["cell"]) == [0.01, 0.05]
    assert index["task_digest"].n_unique() == 2


def test_a_run_holds_its_records_in_one_order(tmp_path, framework):
    """Built in any order, a run lists its records the way a file does.

    Without this the index comes back in a different row order than it went in,
    and a cloud derived after a reload disagrees with one derived before. The
    cloud digest sorts its identities and would report neither.
    """
    made = [make_record(framework, "gC", task="c" * 64),
            make_record(framework, "gA", task="a" * 64)]
    survey = Survey(framework=framework,
                    runs=[make_run(framework, "one", made)])
    assert list(survey.index()["gene"]) == ["gA", "gC"]

    path = tmp_path / "s.h5"
    survey.save(path)
    back = Survey.load(path)
    assert list(back.index()["gene"]) == list(survey.index()["gene"])
    assert [i[1] for i in back.cloud().identity] == \
        [i[1] for i in survey.cloud().identity]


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


def test_a_reloaded_record_stamps_the_digest_it_was_saved_with(tmp_path,
                                                               framework):
    """The result digest reads each elite as newick text.

    A record read back from a file gives that text as the file stores it and
    does not write the tree again.  The two must agree, or a survey that was
    stored and read back would claim a different result from the same elites.
    """
    rec = make_record(framework, "gA", keys=((0, 0), (1, 0), (0, 1)))
    before = rec.stamp_result()
    path = tmp_path / "s.h5"
    Survey(framework=framework, runs=[make_run(framework, "r", [rec])]).save(path)
    loaded = Survey.load(path).runs[0].surveys[0]
    assert loaded.stamp_result() == before
    for key in loaded.archive.keys:
        assert loaded.archive.newick_at(key) == \
            loaded.archive.tree_at(key).as_newick()


def test_a_run_id_follows_the_framework_the_work_and_the_provenance(framework):
    """A run separated from its file still says where it belongs."""
    a = make_run(framework, "x", [make_record(framework, "gA")])
    b = make_run(framework, "x", [make_record(framework, "gA")])
    c = make_run(framework, "x", [make_record(framework, "gA")],
                 when="2026-09-09T00:00:00+00:00")
    assert a.run_id == b.run_id
    assert a.run_id != c.run_id
    assert a.framework_digest == framework.digest()


def test_the_provenance_names_the_code_that_ran(tmp_path, monkeypatch):
    """A commit, whether the tree differed from it, and the script's text.

    A script outside version control can decide what a run does, so its
    digest is recorded beside the commit.
    """
    import hashlib
    import sys

    from hifuku.survey_io import _provenance
    script = tmp_path / "sweep.py"
    script.write_text("print('a sweep')\n")
    monkeypatch.setattr(sys, "argv", [str(script), "--rounds", "1"])
    prov = _provenance("cpu", "tester")
    assert prov["entry_point"] == str(script)
    assert prov["entry_sha256"] == hashlib.sha256(
        script.read_bytes()).hexdigest()
    assert prov["git_dirty"] in ("true", "false", "unknown")
    assert all(isinstance(v, str) for v in prov.values())


def test_an_older_schema_is_refused_by_number(tmp_path, two_run_survey):
    path = tmp_path / "s.h5"
    two_run_survey.save(path)
    with h5py.File(path, "a") as f:
        f.attrs["schema_version"] = 5
    with pytest.raises(ValueError, match="schema version 5"):
        Survey.load(path)


def test_the_cloud_names_the_run_each_point_came_from(two_run_survey):
    """Two runs of one gene fill the same niches with different trees."""
    identity = two_run_survey.cloud().identity
    assert len(set(identity)) == len(identity)
    assert {p.run_id for p in two_run_survey.points()} == \
        {r.run_id for r in two_run_survey.runs}


def test_the_frame_carries_the_run(two_run_survey):
    frame = two_run_survey.frame()
    assert "run" in frame.columns
    assert frame["run"].n_unique() == 2
    # A row per niche, where the index has a row per survey.
    assert frame.height >= two_run_survey.index().height
    assert set(frame["label"]) == {"first", "second"}


def test_the_schema_version_is_written(tmp_path, two_run_survey):
    path = tmp_path / "s.h5"
    two_run_survey.save(path)
    with h5py.File(path, "r") as f:
        assert int(f.attrs["schema_version"]) == _SCHEMA_VERSION
        assert bool(f.attrs["self_contained"]) is True


class TestTheFileRecordsTheShapeEachGeneRanAt:
    """A survey that sizes itself to the device runs each gene at its own shape.

    The walker count and the checkpoint cadence are not part of what a batch
    asked, so they do not enter the task digest.  They are part of what the
    machine did, so a file that holds a survey says what they were.
    """

    def test_the_index_names_the_shape(self, framework):
        from tests.conftest import make_record, make_run
        survey = Survey(framework=framework, runs=[make_run(
            framework, "sized",
            [make_record(framework, "gA", n_walkers=161,
                         checkpoint_every=1288)])])
        row = survey.index().row(0, named=True)
        assert row["n_walkers"] == 161
        assert row["checkpoint_every"] == 1288

    def test_the_shape_survives_a_round_trip(self, tmp_path, framework):
        from tests.conftest import make_record, make_run
        path = tmp_path / "s.h5"
        Survey(framework=framework, runs=[make_run(
            framework, "sized",
            [make_record(framework, "gA", n_walkers=161,
                         checkpoint_every=1288)])]).save(path)
        record = Survey.load(path).runs[0].surveys[0]
        assert record.n_walkers == 161
        assert record.checkpoint_every == 1288

    def test_two_genes_of_one_run_may_have_different_shapes(self, tmp_path,
                                                            framework):
        """A wide alignment fits fewer walkers than a narrow one on one device."""
        from tests.conftest import make_record, make_run
        path = tmp_path / "s.h5"
        Survey(framework=framework, runs=[make_run(framework, "sized", [
            make_record(framework, "gA", task="a" * 64, n_walkers=161),
            make_record(framework, "gB", task="b" * 64, n_walkers=512),
        ])]).save(path)
        index = Survey.load(path).index().sort("gene")
        assert list(index["n_walkers"]) == [161, 512]


class TestTheFileSaysWhenAnArchiveFilled:
    """A device archive holds its elites in a pool of fixed capacity.

    A survey that reaches more niches than that drops the rest and finishes,
    because what it found is still a survey of the region it covered.  A reader
    has to be able to tell that from a survey that found everything there was,
    so the file records how much was lost and how much room there was.
    """

    def _survey(self, framework, **kw):
        from tests.conftest import make_record, make_run
        return Survey(framework=framework, runs=[make_run(
            framework, "filled", [make_record(framework, "gA", **kw)])])

    def test_a_full_archive_is_recorded(self, tmp_path, framework):
        path = tmp_path / "s.h5"
        self._survey(framework, n_dropped=1200, capacity=4096).save(path)
        record = Survey.load(path).runs[0].surveys[0]
        assert record.n_dropped == 1200
        assert record.capacity == 4096
        assert record.saturated

    def test_an_archive_with_room_is_recorded_too(self, tmp_path, framework):
        path = tmp_path / "s.h5"
        self._survey(framework, n_dropped=0, capacity=4096).save(path)
        record = Survey.load(path).runs[0].surveys[0]
        assert record.n_dropped == 0
        assert not record.saturated

    def test_the_index_names_what_was_lost(self, framework):
        row = self._survey(framework, n_dropped=7,
                           capacity=64).index().row(0, named=True)
        assert row["n_dropped"] == 7
        assert row["capacity"] == 64

    def test_a_reader_can_sort_the_saturated_runs_out(self, tmp_path,
                                                      framework):
        """The point of recording it: telling a full archive from a complete one."""
        from tests.conftest import make_record, make_run
        path = tmp_path / "s.h5"
        Survey(framework=framework, runs=[make_run(framework, "mixed", [
            make_record(framework, "gA", task="a" * 64, n_dropped=0),
            make_record(framework, "gB", task="b" * 64, n_dropped=99),
        ])]).save(path)
        index = Survey.load(path).index().sort("gene")
        assert list(index["n_dropped"]) == [0, 99]


class TestEachQuantityCarriesItsPrecision:
    """A record says how precisely each stored quantity was computed.

    The device and the host compute the log-likelihood, the residual and the
    branch lengths at different precisions, so a comparison between two records
    needs the precision of each side.  A comparison refuses a record that
    states none rather than guessing.
    """

    PRECISION = {"logL": "float32", "z": "float32", "edge_len": "float32"}

    def _saved(self, tmp_path, framework):
        rec = make_record(framework, "gA", precision=dict(self.PRECISION))
        path = tmp_path / "s.h5"
        Survey(framework=framework,
               runs=[make_run(framework, "r", [rec])]).save(path)
        return path

    def test_the_precision_survives_the_round_trip(self, tmp_path, framework):
        path = self._saved(tmp_path, framework)
        assert Survey.load(path).runs[0].surveys[0].precision == self.PRECISION

    def test_this_build_writes_version_seventeen(self):
        assert _SCHEMA_VERSION == 17


def _bytes(value):
    return value.encode() if isinstance(value, str) else value


# ---- the landscape and the move tally ----------------------------------------

def _write_one_record(spec, framework, path):
    """Survey gA briefly on the host, seal the record and write it to ``path``."""
    from hifuku.batch import Batch, WorkSpec
    from hifuku.survey_io import SurveyRun

    batch = Batch(framework=spec, label="one",
                  work=[WorkSpec(chart=0, genes=["gA"])],
                  params=dict(cell=0.05, seed=0, force_full_run=True,
                              logl_margin=50.0, n_iters=1000))
    run = SurveyRun.prepare(batch, framework, device="cpu")
    record = run.execute(run.tasks[0], monitor=False)
    Survey(framework=framework, runs=[run.finish()]).save(path)
    return record


def _record_group(f):
    run = next(iter(f["runs"].values()))
    return next(iter(run["surveys"].values()))


class TestARecordHoldsItsLandscapeAndTally:

    def test_a_record_round_trips_landscape_and_moves(
            self, tmp_path, synthetic_spec, framework):
        from hifuku.constants import LANDSCAPE_WIDTH, MOVE_COUNTERS
        path = tmp_path / "one.h5"
        written = _write_one_record(synthetic_spec, framework, path)
        rec = Survey.load(path).runs[0].surveys[0]
        assert rec.landscape.shape == (rec.history.shape[0], LANDSCAPE_WIDTH)
        assert rec.moves.shape == (rec.history.shape[0], 4,
                                   len(MOVE_COUNTERS))
        assert np.array_equal(rec.landscape, written.landscape,
                              equal_nan=True)
        assert np.array_equal(rec.moves, written.moves)
        assert np.array_equal(rec.snapshot.moves_total,
                              written.snapshot.moves_total)
        assert rec.checkpoint_seconds == written.checkpoint_seconds

    def test_a_record_states_the_seconds_of_each_checkpoint(
            self, tmp_path, synthetic_spec, framework):
        rec = _write_one_record(synthetic_spec, framework, tmp_path / "one.h5")
        assert len(rec.checkpoint_seconds) == rec.history.shape[0] - 1

    def test_changing_one_tally_count_breaks_the_seal(
            self, tmp_path, synthetic_spec, framework):
        path = tmp_path / "one.h5"
        _write_one_record(synthetic_spec, framework, path)
        with h5py.File(path, "r+") as f:
            _record_group(f)["moves"][1, 0, 0] += 1
        assert Survey.load(path, verify=False).verify() != []

    def test_changing_one_landscape_value_breaks_the_seal(
            self, tmp_path, synthetic_spec, framework):
        path = tmp_path / "one.h5"
        _write_one_record(synthetic_spec, framework, path)
        with h5py.File(path, "r+") as f:
            _record_group(f)["landscape"][1, 0] += 1.0
        assert Survey.load(path, verify=False).verify() != []

    def test_changing_the_cumulative_tally_breaks_the_seal(
            self, tmp_path, synthetic_spec, framework):
        path = tmp_path / "one.h5"
        _write_one_record(synthetic_spec, framework, path)
        with h5py.File(path, "r+") as f:
            _record_group(f)["snapshot/moves_total"][0, 0] += 1
        assert Survey.load(path, verify=False).verify() != []

    def test_changing_a_checkpoint_time_breaks_the_seal(
            self, tmp_path, synthetic_spec, framework):
        path = tmp_path / "one.h5"
        _write_one_record(synthetic_spec, framework, path)
        with h5py.File(path, "r+") as f:
            _record_group(f)["checkpoint_seconds"][0] += 1.0
        assert Survey.load(path, verify=False).verify() != []

    @pytest.mark.parametrize("name", ["landscape", "moves",
                                      "checkpoint_seconds", "qd",
                                      "snapshot/moves_total"])
    def test_a_record_without_a_dataset_is_refused(
            self, tmp_path, synthetic_spec, framework, name):
        path = tmp_path / "one.h5"
        _write_one_record(synthetic_spec, framework, path)
        with h5py.File(path, "r+") as f:
            del _record_group(f)[name]
        with pytest.raises(ValueError, match=name.split("/")[-1]):
            Survey.load(path, verify=False)


# ---- the schema of each record -------------------------------------------------

class TestARecordStatesItsSchema:

    def test_a_new_record_is_of_schema_17(self, tmp_path, synthetic_spec,
                                          framework):
        path = tmp_path / "one.h5"
        written = _write_one_record(synthetic_spec, framework, path)
        assert written.schema_version == 17
        with h5py.File(path, "r") as f:
            group = _record_group(f)
            assert int(group.attrs["schema_version"]) == 17
            assert "halted" in group.attrs and "converged" not in group.attrs
        assert Survey.load(path).runs[0].surveys[0].schema_version == 17

    def test_each_elite_keeps_its_place_through_the_file(self, tmp_path, synthetic_spec,
                                                         framework):
        """The chart coordinates the engine gave each elite are written, read
        back unchanged, and covered by the seal."""
        path = tmp_path / "one.h5"
        written = _write_one_record(synthetic_spec, framework, path)
        read = Survey.load(path).runs[0].surveys[0]
        places = {k: written.archive.elites[k].lam for k in written.archive.keys}
        assert all(p is not None for p in places.values())
        assert {k: read.archive.elites[k].lam for k in read.archive.keys} == places
        with h5py.File(path, "r+") as f:
            lam = _record_group(f)["lam"]
            lam[0, 0] = lam[0, 0] + 1e-6
        with pytest.raises(ValueError):
            Survey.load(path)

    @pytest.mark.parametrize("version, commit", [
        (6, "08b855182747"), (11, "08b855182747"), (12, "08b855182747"),
        (13, "08b855182747"), (14, "08b855182747"), (15, "f2eb532eb719"),
        (16, "731c50c9c2ba")])
    def test_an_earlier_file_is_refused_with_the_commit_that_reads_it(
            self, tmp_path, synthetic_spec, framework, version, commit):
        path = tmp_path / "one.h5"
        _write_one_record(synthetic_spec, framework, path)
        with h5py.File(path, "r+") as f:
            f.attrs["schema_version"] = version
        with pytest.raises(ValueError, match=f"schema version {version}.*"
                                             f"{commit}"):
            Survey.load(path, verify=False)

    def test_an_earlier_record_in_a_current_file_is_refused(
            self, tmp_path, synthetic_spec, framework):
        """Appending a run stamps the file and leaves its older records as
        they were, so a file of the current version can hold an earlier one."""
        path = tmp_path / "one.h5"
        _write_one_record(synthetic_spec, framework, path)
        with h5py.File(path, "r+") as f:
            _record_group(f).attrs["schema_version"] = 14
        with pytest.raises(ValueError, match="the record .* schema version 14"):
            Survey.load(path, verify=False)

    def test_a_record_that_states_no_version_is_refused(
            self, tmp_path, synthetic_spec, framework):
        """Such a record was written at version 11 or before."""
        path = tmp_path / "one.h5"
        _write_one_record(synthetic_spec, framework, path)
        with h5py.File(path, "r+") as f:
            del _record_group(f).attrs["schema_version"]
        with pytest.raises(ValueError, match="schema version 11"):
            Survey.load(path, verify=False)


# ---- the QD-score rows ---------------------------------------------------------

class TestARecordHoldsItsQdRows:

    def test_a_record_round_trips_its_qd_rows(
            self, tmp_path, synthetic_spec, framework):
        path = tmp_path / "one.h5"
        written = _write_one_record(synthetic_spec, framework, path)
        rec = Survey.load(path).runs[0].surveys[0]
        assert rec.qd.shape == (rec.landscape.shape[0], 3)
        assert np.array_equal(rec.qd, written.qd)
        assert np.array_equal(rec.snapshot.qd, written.qd)

    def test_changing_one_qd_value_breaks_the_seal(
            self, tmp_path, synthetic_spec, framework):
        path = tmp_path / "one.h5"
        _write_one_record(synthetic_spec, framework, path)
        with h5py.File(path, "r+") as f:
            _record_group(f)["qd"][1, 0] += 1.0
        assert Survey.load(path, verify=False).verify() != []

    def test_a_record_without_qd_rows_is_not_written(
            self, tmp_path, synthetic_spec, framework):
        import dataclasses
        path = tmp_path / "one.h5"
        _write_one_record(synthetic_spec, framework, path)
        survey = Survey.load(path)
        rec = survey.runs[0].surveys[0]
        survey.runs[0].surveys[0] = dataclasses.replace(rec, qd=None)
        with pytest.raises(ValueError, match="lacks qd"):
            survey.save(tmp_path / "again.h5")


def test_a_run_gives_the_record_of_an_executed_task_and_none_before(
        synthetic_spec, framework):
    from hifuku.batch import Batch, WorkSpec
    from hifuku.survey_io import SurveyRun

    batch = Batch(framework=synthetic_spec, label="one",
                  work=[WorkSpec(chart=0, genes=["gA"])],
                  params=dict(cell=0.05, seed=0, force_full_run=True,
                              logl_margin=50.0, n_iters=1000))
    run = SurveyRun.prepare(batch, framework, device="cpu")
    task = run.tasks[0]
    assert run.record(task.chart, task.gene) is None
    record = run.execute(task, monitor=False)
    assert run.record(task.chart, task.gene) is record
