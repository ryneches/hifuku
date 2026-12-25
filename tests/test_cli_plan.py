"""Tests for the batch-file entry point and the generated parameter flags.

Every field of :class:`~hifuku.params.ArchiveParams` and
:class:`~hifuku.params.GpuParams` is one TOML key and one command-line flag, and
the flags are generated from ``dataclasses.fields()``.  A hand-written flag list
drifts from the dataclass, and the result is a parameter that exists, accepts a
value, and changes nothing.  The surface test below is what stops that.
"""
from __future__ import annotations

import dataclasses
import textwrap

import pytest

from hifuku.batch import Batch
from hifuku.cli import build_parser, main
from hifuku.params import UNSET, ArchiveParams, GpuParams
from hifuku.survey_io import Survey

from tests.fixture_inputs import SYNTHETIC_2D as _SYNTH  # noqa: E402

pytestmark = pytest.mark.skipif(not (_SYNTH / "geneA.fasta").exists(),
                                reason="synthetic dataset absent")


def _flag(name):
    return "--" + name.replace("_", "-")


def _batch_file(tmp_path, extra_params="", work=None, charts=None):
    """A batch with its framework written inline: four genes, two charts."""
    work = work or textwrap.dedent("""
        [[work]]
        chart = 0
        genes = ["geneA", "geneD"]

        [[work]]
        chart = 1
        genes = ["geneB"]
    """)
    charts = charts or textwrap.dedent("""
        [[charts]]
        anchors = ["geneA", "geneB", "geneC"]

        [[charts]]
        anchors = ["geneB", "geneC", "geneD"]
    """)
    path = tmp_path / "batch.toml"
    path.write_text(textwrap.dedent(f"""
        label = "two-charts"
    """) + work + textwrap.dedent(f"""
        [params]
        cell = 0.125
        n_iters = 2000
        seed = 0
        logl_margin = 15.0
        halt = false
        {extra_params}

        [framework]
        model = "jc69"
        w = 0.5

        [alignments]
        geneA = "{_SYNTH / 'geneA.fasta'}"
        geneB = "{_SYNTH / 'geneB.fasta'}"
        geneC = "{_SYNTH / 'geneC.fasta'}"
        geneD = "{tmp_path / 'geneD.fasta'}"
    """) + charts)
    import shutil
    shutil.copy(_SYNTH / "geneA.fasta", tmp_path / "geneD.fasta")
    return path


# ---- surface parity --------------------------------------------------------

def test_every_archive_parameter_has_a_flag():
    """This test is what stops a parameter from existing without doing anything."""
    parser = build_parser()
    survey = parser._subparsers._group_actions[0].choices["survey"]
    flags = {opt for action in survey._actions for opt in action.option_strings}
    for f in dataclasses.fields(ArchiveParams):
        assert _flag(f.name) in flags, f.name


def test_every_device_parameter_has_a_flag():
    parser = build_parser()
    survey = parser._subparsers._group_actions[0].choices["survey"]
    flags = {opt for action in survey._actions for opt in action.option_strings}
    for f in dataclasses.fields(GpuParams):
        assert _flag(f.name) in flags, f.name


def test_every_archive_parameter_is_a_toml_key(tmp_path):
    """The same name reaches the plan file and the command line."""
    for f in dataclasses.fields(ArchiveParams):
        value = {"int": "3", "float": "0.5", "bool": "true",
                 "str": '"rate"', "float | None": "0.5", "int | str": "3",
                 "float | str": "0.5"}[f.type]
        # The four move shares are one probability and are refused unless they
        # come to 1, so a share cannot take the generic value above on its own.
        # Its own default keeps the mix whole and still proves the name travels.
        if f.name.startswith("p_move_"):
            value = repr(f.default)
        # logl_floor and logl_margin exclude each other, and TOML has no null,
        # so a batch file turns the other one off with the string "none".
        extra = ('logl_margin = "none"' if f.name == "logl_floor" else "")
        # A parameter of the rate rule is refused unless the rate rule runs.
        if f.name.startswith("rate_"):
            extra = 'halt_rule = "rate"'
        path = tmp_path / "p.toml"
        path.write_text(textwrap.dedent(f"""
            label = "one"
            [[work]]
            chart = 0
            genes = ["geneA"]
            [params]
            {extra}
            {f.name} = {value}
            [framework]
            model = "jc69"
            [alignments]
            geneA = "{_SYNTH / 'geneA.fasta'}"
            geneB = "{_SYNTH / 'geneB.fasta'}"
            geneC = "{_SYNTH / 'geneC.fasta'}"
            [[charts]]
            anchors = ["geneA", "geneB", "geneC"]
        """))
        assert f.name in Batch.from_toml(path).params


def test_an_unsupplied_flag_does_not_override_the_plan():
    parser = build_parser()
    args = parser.parse_args(["survey", "plan.toml", "out.h5"])
    assert args.n_iters is UNSET
    assert args.cell is UNSET


def test_a_supplied_flag_is_read():
    parser = build_parser()
    args = parser.parse_args(["survey", "plan.toml", "out.h5",
                              "--n-iters", "1234"])
    assert args.n_iters == 1234


def test_a_boolean_parameter_has_a_negative_flag():
    parser = build_parser()
    on = parser.parse_args(["survey", "p.toml", "o.h5", "--halt"])
    off = parser.parse_args(["survey", "p.toml", "o.h5", "--no-halt"])
    assert on.halt is True
    assert off.halt is False


def test_an_optional_float_accepts_none():
    """logl_margin = None turns the log-likelihood gate off."""
    parser = build_parser()
    args = parser.parse_args(["survey", "p.toml", "o.h5",
                              "--logl-margin", "none"])
    assert args.logl_margin is None


# ---- precedence ------------------------------------------------------------

def test_a_flag_overrides_a_batch_file_value(tmp_path):
    path = _batch_file(tmp_path)
    out = tmp_path / "out.h5"
    main(["survey", str(path), str(out), "--device", "cpu",
          "--n-iters", "1000"])
    survey = Survey.load(out)
    assert survey.runs[0].surveys[0].n_iters == 1000


def _survey_the_batch(folder):
    """Survey the batch of :func:`_batch_file` in ``folder``, with no
    ``--n-iters``, so the survey length comes from the batch file."""
    main(["survey", str(_batch_file(folder)), str(folder / "out.h5"),
          "--device", "cpu", "--description", "four genes, two charts"])


@pytest.fixture
def batch_survey(tmp_path_factory, tmp_path):
    """The survey file of the batch, written by the survey command once per
    suite run.  Each test gets its own copy."""
    from tests.scheduling import copy_of, shared_folder
    folder = shared_folder(tmp_path_factory, "test_cli_plan-batch_survey",
                           _survey_the_batch)
    return copy_of(folder / "out.h5", tmp_path / "out.h5")


def test_the_batch_file_value_is_used_without_a_flag(batch_survey):
    survey = Survey.load(batch_survey)
    assert survey.runs[0].surveys[0].n_iters == 2000


# ---- the batch-file entry point --------------------------------------------

def test_a_batch_file_with_two_charts_produces_both(batch_survey):
    survey = Survey.load(batch_survey)
    assert len(survey.alignments) == 4
    assert len(survey.charts) == 2
    placed = {(rec.chart, rec.gene) for _run, rec in survey.records()}
    assert placed == {(0, "geneA"), (0, "geneD"), (1, "geneB")}
    assert survey.description == "four genes, two charts"


def test_the_run_is_named_by_the_batch(batch_survey):
    """The label is what makes two runs in one file readable."""
    survey = Survey.load(batch_survey)
    assert survey.runs[0].label == "two-charts"
    assert survey.runs[0].group_name.startswith("two-charts-")


def test_inspect_lists_both_charts(batch_survey, capsys):
    main(["inspect", str(batch_survey)])
    printed = capsys.readouterr().out
    # Each chart is listed by position and by the name it is selected by.
    assert "chart 0 geneA+geneB+geneC:" in printed
    assert "chart 1 geneB+geneC+geneD:" in printed


# ---- the flag form ---------------------------------------------------------

@pytest.mark.milestone
def test_four_alignments_are_accepted(tmp_path):
    """The three-alignment guard is gone.  The same four alignments are
    surveyed with two charts in test_the_chart_flag_repeats_for_more_charts."""
    import shutil
    d = tmp_path / "geneD.fasta"
    shutil.copy(_SYNTH / "geneA.fasta", d)
    out = tmp_path / "out.h5"
    main(["survey",
          str(_SYNTH / "geneA.fasta"), str(_SYNTH / "geneB.fasta"),
          str(_SYNTH / "geneC.fasta"), str(d), str(out),
          "--device", "cpu", "--model", "jc69", "--metric", "branch_score",
          "--cell", "0.125",
          "--n-iters", "2000", "--no-halt",
          "--chart", "geneA,geneB,geneC"])
    survey = Survey.load(out)
    assert len(survey.alignments) == 4
    assert len(survey.charts) == 1


def test_the_chart_flag_repeats_for_more_charts(tmp_path):
    import shutil
    d = tmp_path / "geneD.fasta"
    shutil.copy(_SYNTH / "geneA.fasta", d)
    out = tmp_path / "out.h5"
    main(["survey",
          str(_SYNTH / "geneA.fasta"), str(_SYNTH / "geneB.fasta"),
          str(_SYNTH / "geneC.fasta"), str(d), str(out),
          "--device", "cpu", "--model", "jc69", "--metric", "branch_score",
          "--cell", "0.125",
          "--n-iters", "2000", "--no-halt",
          "--chart", "geneA,geneB,geneC", "--chart", "geneB,geneC,geneD",
          "--gene", "geneA"])
    survey = Survey.load(out)
    assert len(survey.charts) == 2
    placed = {(rec.chart, rec.gene) for _run, rec in survey.records()}
    assert placed == {(0, "geneA"), (1, "geneA")}


def test_a_bad_chart_label_exits(tmp_path, capsys):
    out = tmp_path / "out.h5"
    with pytest.raises(SystemExit):
        main(["survey",
              str(_SYNTH / "geneA.fasta"), str(_SYNTH / "geneB.fasta"),
              str(_SYNTH / "geneC.fasta"), str(out),
              "--device", "cpu", "--chart", "geneA,geneB,MISSING"])
    assert "MISSING" in capsys.readouterr().err


def test_a_batch_file_with_a_bad_anchor_exits(tmp_path, capsys):
    path = tmp_path / "bad.toml"
    path.write_text(textwrap.dedent(f"""
        label = "bad"
        [[work]]
        chart = 0
        genes = ["geneA"]
        [framework]
        model = "jc69"
        [alignments]
        geneA = "{_SYNTH / 'geneA.fasta'}"
        geneB = "{_SYNTH / 'geneB.fasta'}"
        geneC = "{_SYNTH / 'geneC.fasta'}"
        [[charts]]
        anchors = ["geneA", "geneB", "NOPE"]
    """))
    with pytest.raises(SystemExit):
        main(["survey", str(path), str(tmp_path / "o.h5"), "--device", "cpu"])
    assert "NOPE" in capsys.readouterr().err


def test_a_batch_file_naming_a_missing_gene_exits(tmp_path, capsys):
    """A gene is checked against the framework, not against the chart."""
    path = tmp_path / "bad.toml"
    path.write_text(textwrap.dedent(f"""
        label = "bad"
        [[work]]
        chart = 0
        genes = ["geneZ"]
        [framework]
        model = "jc69"
        [alignments]
        geneA = "{_SYNTH / 'geneA.fasta'}"
        geneB = "{_SYNTH / 'geneB.fasta'}"
        geneC = "{_SYNTH / 'geneC.fasta'}"
        [[charts]]
        anchors = ["geneA", "geneB", "geneC"]
    """))
    with pytest.raises(SystemExit):
        main(["survey", str(path), str(tmp_path / "o.h5"), "--device", "cpu"])
    assert "geneZ" in capsys.readouterr().err
