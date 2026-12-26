"""The command-line surfaces the framework and the batch make possible.

Three commands come out of the split. ``hifuku framework write`` records a
coordinate system as a recipe, ``hifuku framework build`` turns that recipe into
a project file holding no runs, and ``hifuku merge`` puts files back together.
``hifuku survey`` gains the ability to append, which is what lets one project
file grow over months.

The same two commands serve one machine and a cluster, in a different order. On
one machine, survey creates the file. On a cluster, the framework is built once,
copied out, surveyed on each node, and merged back.
"""
from __future__ import annotations

import textwrap

import pytest

from hifuku.batch import Batch
from hifuku.cli import main
from hifuku.framework import FrameworkSpec
from hifuku.survey_io import Survey

from tests.fixture_inputs import SYNTHETIC_2D as _SYNTH  # noqa: E402

pytestmark = pytest.mark.skipif(not (_SYNTH / "geneA.fasta").exists(),
                                reason="synthetic dataset absent")

_ALNS = [str(_SYNTH / f"gene{g}.fasta") for g in ("A", "B", "C")]
_FAST = ["--n-iters", "600", "--cell", "0.2", "--no-halt",
         "--device", "cpu"]


@pytest.fixture
def framework_file(tmp_path):
    out = tmp_path / "markers.toml"
    main(["framework", "write", *_ALNS, "--out", str(out), "--model", "jc69",
          "--metric", "branch_score", "--chart", "geneA,geneB,geneC"])
    return out


@pytest.fixture
def batch_file(tmp_path, framework_file):
    path = tmp_path / "pass1.toml"
    path.write_text(textwrap.dedent(f"""
        framework = "{framework_file.name}"
        label = "pass1"

        [[work]]
        chart = 0
        genes = ["geneA"]

        [params]
        n_iters = 600
        cell = 0.2
        halt = false
    """))
    return path


# ---- writing a framework ---------------------------------------------------

def test_the_framework_command_writes_a_readable_spec(tmp_path):
    out = tmp_path / "f.toml"
    main(["framework", "write", *_ALNS, "--out", str(out),
          "--chart", "geneA,geneB,geneC", "--model", "jc69",
          "--metric", "branch_score"])
    spec = FrameworkSpec.from_toml(out)
    assert spec.charts == [("geneA", "geneB", "geneC")]
    assert set(spec.alignments) == {"geneA", "geneB", "geneC"}
    assert spec.model == "jc69"


def test_writing_a_framework_reads_no_alignment(tmp_path):
    """A recipe is text. Nothing is built until somebody asks for it."""
    import hifuku.nj

    out = tmp_path / "f.toml"
    calls = []
    original = hifuku.nj.nj_tree
    hifuku.nj.nj_tree = lambda *a, **k: calls.append(1) or original(*a, **k)
    try:
        main(["framework", "write", *_ALNS, "--out", str(out),
              "--chart", "geneA,geneB,geneC"])
    finally:
        hifuku.nj.nj_tree = original
    assert calls == []


def test_a_chart_may_be_named_where_it_is_written(tmp_path):
    out = tmp_path / "f.toml"
    main(["framework", "write", *_ALNS, "--out", str(out),
          "--chart", "geneA,geneB,geneC", "--chart-label", "the-good-one"])
    assert FrameworkSpec.from_toml(out).chart_labels == ["the-good-one"]


# ---- building one into a project file --------------------------------------

def test_a_built_framework_holds_no_runs(tmp_path, framework_file):
    """The first step of the cluster workflow, and a complete file already."""
    out = tmp_path / "project.h5"
    main(["framework", "build", str(framework_file), "--out", str(out)])
    survey = Survey.load(out)
    assert survey.runs == []
    assert survey.index().height == 0
    assert survey.framework.chart_labels == ["geneA+geneB+geneC"]
    assert survey.label == "project"


def test_a_built_framework_can_be_surveyed_into(tmp_path, framework_file,
                                                batch_file):
    """Build once, then survey into it, which is the cluster order."""
    out = tmp_path / "project.h5"
    main(["framework", "build", str(framework_file), "--out", str(out)])
    main(["survey", str(batch_file), str(out), *_FAST])
    survey = Survey.load(out)
    assert survey.index().height == 1
    assert survey.runs[0].label == "pass1"


# ---- survey creates or appends ---------------------------------------------

def test_a_survey_names_its_run(tmp_path, batch_file):
    out = tmp_path / "s.h5"
    main(["survey", str(batch_file), str(out), "--label", "pass1", *_FAST])
    assert set(Survey.load(out).index()["label"]) == {"pass1"}


def test_a_second_survey_appends_to_the_project_file(tmp_path, batch_file):
    """Two batches into one file is the point of the framework."""
    out = tmp_path / "s.h5"
    main(["survey", str(batch_file), str(out), "--label", "sketch",
          "--device", "cpu", "--n-iters", "600", "--cell", "0.4",
          "--no-halt"])
    main(["survey", str(batch_file), str(out), "--label", "deep",
          "--device", "cpu", "--n-iters", "600", "--cell", "0.1",
          "--no-halt"])
    index = Survey.load(out).index()
    assert index["run"].n_unique() == 2
    assert sorted(index["cell"]) == [0.1, 0.4]
    assert set(index["label"]) == {"sketch", "deep"}


def test_appending_leaves_the_first_run_untouched(tmp_path, batch_file):
    """The reason append exists rather than a read and a rewrite."""
    import h5py

    def _payload(path, name):
        with h5py.File(path, "r") as f:
            group = f[f"runs/{name}/surveys"]
            survey = group[list(group)[0]]
            trees = [t.decode() if isinstance(t, bytes) else t
                     for t in survey["tree"][()]]
            return trees, survey["logL"][()].tolist()

    out = tmp_path / "s.h5"
    main(["survey", str(batch_file), str(out), "--label", "one", *_FAST])
    with h5py.File(out, "r") as f:
        name = list(f["runs"])[0]
    before = _payload(out, name)
    assert before[0]                     # the run holds trees to begin with

    main(["survey", str(batch_file), str(out), "--label", "two",
          "--device", "cpu", "--n-iters", "700", "--cell", "0.2",
          "--no-halt"])
    assert _payload(out, name) == before


def test_surveying_into_another_framework_refuses(tmp_path, batch_file):
    """The check the framework digest exists to make, at the command line."""
    out = tmp_path / "s.h5"
    main(["survey", str(batch_file), str(out), *_FAST])
    other = tmp_path / "other.toml"
    main(["framework", "write", *_ALNS, "--out", str(other),
          "--model", "jc69", "--metric", "branch_score",
          "--chart", "geneA,geneB,geneC", "--w", "0.25"])
    other_batch = tmp_path / "other-batch.toml"
    other_batch.write_text(
        f'framework = "{other.name}"\nlabel = "x"\n\n'
        '[[work]]\nchart = 0\ngenes = ["geneA"]\n\n'
        '[params]\nn_iters = 600\nhalt = false\n')
    with pytest.raises(SystemExit):
        main(["survey", str(other_batch), str(out), "--device", "cpu"])


def test_surveying_straight_from_alignments_still_works(tmp_path):
    """The invocation that names no file but the alignments, unchanged."""
    out = tmp_path / "s.h5"
    main(["survey", *_ALNS, str(out), "--chart", "geneA,geneB,geneC",
          "--gene", "geneA", "--model", "jc69",
          "--metric", "branch_score", *_FAST])
    assert Survey.load(out).index().height == 1


def test_a_plan_file_is_refused_and_named(tmp_path):
    """The format is gone, and the error says which format it was."""
    path = tmp_path / "plan.toml"
    path.write_text(textwrap.dedent(f"""
        model = "jc69"
        [alignments]
        geneA = "{_SYNTH / 'geneA.fasta'}"
        geneB = "{_SYNTH / 'geneB.fasta'}"
        geneC = "{_SYNTH / 'geneC.fasta'}"
        [[charts]]
        anchors = ["geneA", "geneB", "geneC"]
        genes = ["geneA"]
    """))
    with pytest.raises(SystemExit):
        main(["survey", str(path), str(tmp_path / "s.h5"), "--device", "cpu"])


# ---- merge -----------------------------------------------------------------

def test_merge_puts_two_files_together(tmp_path, batch_file):
    a, b = tmp_path / "a.h5", tmp_path / "b.h5"
    main(["survey", str(batch_file), str(a), "--label", "one", *_FAST])
    main(["survey", str(batch_file), str(b), "--label", "two",
          "--device", "cpu", "--n-iters", "700", "--cell", "0.2",
          "--no-halt"])
    out = tmp_path / "merged.h5"
    main(["merge", str(out), str(a), str(b)])
    index = Survey.load(out).index()
    assert index.height == 2
    assert set(index["label"]) == {"one", "two"}


def test_merge_reports_the_duplicates_when_asked(tmp_path, batch_file, capsys):
    a, b = tmp_path / "a.h5", tmp_path / "b.h5"
    main(["survey", str(batch_file), str(a), "--label", "one", *_FAST])
    main(["survey", str(batch_file), str(b), "--label", "two", *_FAST])
    capsys.readouterr()
    main(["merge", str(tmp_path / "m.h5"), str(a), str(b), "--report"])
    printed = capsys.readouterr().out
    assert "geneA" in printed
    assert "same task" in printed


def test_merging_across_frameworks_exits(tmp_path, batch_file):
    a = tmp_path / "a.h5"
    main(["survey", str(batch_file), str(a), "--label", "one", *_FAST])
    b = tmp_path / "b.h5"
    main(["survey", *_ALNS, str(b), "--chart", "geneA,geneB,geneC",
          "--gene", "geneA", "--model", "jc69", "--metric", "branch_score",
          "--w", "0.25", *_FAST])
    with pytest.raises(SystemExit):
        main(["merge", str(tmp_path / "no.h5"), str(a), str(b)])


def test_a_linked_merge_says_so(tmp_path, batch_file, capsys):
    a, b = tmp_path / "a.h5", tmp_path / "b.h5"
    main(["survey", str(batch_file), str(a), "--label", "one", *_FAST])
    main(["survey", str(batch_file), str(b), "--label", "two", *_FAST])
    out = tmp_path / "linked.h5"
    capsys.readouterr()
    main(["merge", str(out), str(a), str(b), "--link"])
    assert "not self-contained" in capsys.readouterr().out
