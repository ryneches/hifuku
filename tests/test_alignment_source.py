"""A survey file holds its alignments, so its input files can move.

A framework records each alignment's path and SHA-256 digest.  The path says
where the file was; the digest says which file it is.  A survey file written
now also holds each alignment's bytes, so continuing or replaying it needs no
file outside it.  A file written before held only the path and the digest, so
for those the alignment is found by its digest wherever it now is.
"""
import dataclasses
import hashlib
import shutil
from pathlib import Path

import h5py
import numpy as np
import pytest

from hifuku.alignment import alignment_from_text, load_alignment
from hifuku.batch import Batch, WorkSpec
from hifuku.framework import Framework, FrameworkSpec
from hifuku.replay import replay_record
from hifuku.survey_io import Survey, SurveyRun
from hifuku.taxa import TaxonTable

PARAMS = {"n_iters": 200, "halt": False, "seed": 0}


def _moved_spec(spec, folder):
    """The spec with its alignments moved into ``folder``."""
    folder.mkdir()
    for p in spec.alignments.values():
        shutil.move(p, folder / Path(p).name)


def _batch(spec, label, resume=""):
    return Batch(framework=spec, label=label,
                 work=[WorkSpec(chart=0, genes=["gA"], resume=resume)],
                 params=dict(PARAMS), gpu_params={})


def _without_sources(framework):
    """The framework as a file written before alignments were embedded."""
    framework.alignments[:] = [dataclasses.replace(a, source=None)
                               for a in framework.alignments]
    return framework


def _first_leg(spec, path, framework):
    survey = Survey.run(_batch(spec, "leg1"), framework, device="cpu")
    survey.save(path, device="cpu")


def _second_leg(spec, path, **kw):
    survey = Survey.load(path)
    run = SurveyRun.prepare(_batch(spec, "leg2", resume="leg1"), survey.framework,
                            device="cpu", survey=survey, **kw)
    return run.execute(run.tasks[0], monitor=False)


def test_text_and_file_give_the_same_alignment(synthetic_spec):
    path = synthetic_spec.alignments["gA"]
    a = load_alignment(path, TaxonTable())
    b = alignment_from_text(Path(path).read_text(), TaxonTable())
    assert a.seq_type == b.seq_type
    np.testing.assert_array_equal(a.patterns, b.patterns)
    np.testing.assert_array_equal(a.weights, b.weights)


@pytest.mark.parametrize("ending", ["\n", "\r\n", "\r"], ids=["lf", "crlf", "cr"])
def test_text_reads_as_its_file_with_any_line_ending(ending, tmp_path):
    """A file opened in text mode ends lines at LF, CRLF and CR, so the text
    a survey file holds must read the same with each of them."""
    text = ending.join([">a", "ACGT", ">b", "ACGA", ">c", "AAAA"]) + ending
    path = tmp_path / "a.fasta"
    path.write_bytes(text.encode("utf-8"))
    a = load_alignment(path, TaxonTable())
    b = alignment_from_text(text, TaxonTable())
    assert list(a.index.labels) == list(b.index.labels) == ["a", "b", "c"]
    np.testing.assert_array_equal(a.patterns, b.patterns)
    np.testing.assert_array_equal(a.weights, b.weights)


def test_a_lower_case_x_reads_as_n_in_dna():
    """The DNA alphabet accepts every symbol in either case, "x" included,
    so a DNA alignment with a lower-case "x" is not read as protein."""
    a = alignment_from_text(">a\nACGTx\n>b\nACGTX\n>c\nACGTn\n", TaxonTable())
    assert a.seq_type == "DNA"
    assert a.patterns[:, -1].tolist() == [15, 15, 15]


def test_a_saved_survey_holds_the_bytes_of_each_alignment(synthetic_spec, tmp_path):
    path = tmp_path / "p.h5"
    _first_leg(synthetic_spec, path, Framework.build(synthetic_spec))
    with h5py.File(path, "r") as f:
        for label, source in synthetic_spec.alignments.items():
            g = f[f"framework/alignments/{label}"]
            held = bytes(g["source"][()])
            assert held == Path(source).read_bytes()
            assert hashlib.sha256(held).hexdigest() == g.attrs["sha256"]


def test_a_survey_continues_after_its_inputs_move(synthetic_spec, tmp_path):
    path = tmp_path / "p.h5"
    _first_leg(synthetic_spec, path, Framework.build(synthetic_spec))
    _moved_spec(synthetic_spec, tmp_path / "elsewhere")
    record = _second_leg(synthetic_spec, path)
    assert record.archive.n_filled > 0


def test_a_record_replays_after_its_inputs_move(synthetic_spec, tmp_path):
    path = tmp_path / "p.h5"
    _first_leg(synthetic_spec, path, Framework.build(synthetic_spec))
    _moved_spec(synthetic_spec, tmp_path / "elsewhere")
    assert replay_record(Survey.load(path), "leg1", "gA").matches


def test_an_edit_to_an_input_does_not_reach_a_saved_survey(synthetic_spec, tmp_path):
    """The survey reads the bytes it holds, not the file now at the path."""
    path = tmp_path / "p.h5"
    _first_leg(synthetic_spec, path, Framework.build(synthetic_spec))
    p = Path(synthetic_spec.alignments["gA"])
    p.write_text(p.read_text().replace("EEEEFFFFPP", "EEEEFFFFPY"))
    assert replay_record(Survey.load(path), "leg1", "gA").matches


def test_a_held_alignment_that_does_not_match_its_digest_is_refused(
        synthetic_spec, tmp_path):
    path = tmp_path / "p.h5"
    _first_leg(synthetic_spec, path, Framework.build(synthetic_spec))
    with h5py.File(path, "r+") as f:             # damage the held copy
        g = f["framework/alignments/gA"]
        damaged = bytes(g["source"][()]).replace(b"EEEEFFFFPP", b"EEEEFFFFPY")
        del g["source"]
        g.create_dataset("source", data=np.frombuffer(damaged, dtype=np.uint8))
    with pytest.raises(ValueError, match="does not match"):
        replay_record(Survey.load(path), "leg1", "gA")


def test_an_older_file_finds_a_moved_input_in_a_named_folder(synthetic_spec, tmp_path):
    path = tmp_path / "p.h5"
    _first_leg(synthetic_spec, path, _without_sources(Framework.build(synthetic_spec)))
    _moved_spec(synthetic_spec, tmp_path / "elsewhere")
    record = _second_leg(synthetic_spec, path, data_dirs=[tmp_path / "elsewhere"])
    assert record.archive.n_filled > 0


def test_an_older_file_finds_a_moved_input_through_the_environment(
        synthetic_spec, tmp_path, monkeypatch):
    path = tmp_path / "p.h5"
    _first_leg(synthetic_spec, path, _without_sources(Framework.build(synthetic_spec)))
    _moved_spec(synthetic_spec, tmp_path / "elsewhere")
    monkeypatch.setenv("HIFUKU_DATA", str(tmp_path / "elsewhere"))
    assert replay_record(Survey.load(path), "leg1", "gA").matches


def test_an_older_file_finds_a_renamed_input_by_its_digest(synthetic_spec, tmp_path):
    path = tmp_path / "p.h5"
    _first_leg(synthetic_spec, path, _without_sources(Framework.build(synthetic_spec)))
    folder = tmp_path / "elsewhere" / "deeper"
    folder.mkdir(parents=True)
    for label, p in synthetic_spec.alignments.items():
        shutil.move(p, folder / f"renamed-{label}.faa")
    survey = Survey.load(path)
    assert replay_record(survey, "leg1", "gA",
                         data_dirs=[tmp_path / "elsewhere"]).matches


def test_an_older_file_says_where_to_look_when_an_input_is_gone(
        synthetic_spec, tmp_path, monkeypatch):
    monkeypatch.delenv("HIFUKU_DATA", raising=False)
    path = tmp_path / "p.h5"
    _first_leg(synthetic_spec, path, _without_sources(Framework.build(synthetic_spec)))
    _moved_spec(synthetic_spec, tmp_path / "elsewhere")
    with pytest.raises(ValueError, match="HIFUKU_DATA") as caught:
        replay_record(Survey.load(path), "leg1", "gA")
    info_digest = hashlib.sha256(
        (tmp_path / "elsewhere" / "gA.faa").read_bytes()).hexdigest()
    assert info_digest[:12] in str(caught.value)


def test_an_older_file_refuses_an_edited_input(synthetic_spec, tmp_path, monkeypatch):
    """An edited file at the recorded path is not the alignment the survey
    used, and no other copy is found."""
    monkeypatch.delenv("HIFUKU_DATA", raising=False)
    path = tmp_path / "p.h5"
    _first_leg(synthetic_spec, path, _without_sources(Framework.build(synthetic_spec)))
    p = Path(synthetic_spec.alignments["gA"])
    p.write_text(p.read_text().replace("EEEEFFFFPP", "EEEEFFFFPY"))
    with pytest.raises(ValueError, match="different content"):
        replay_record(Survey.load(path), "leg1", "gA")


def test_an_older_file_takes_the_path_the_batch_names(synthetic_spec, tmp_path):
    """A batch names its framework's alignments where they are now, so a
    survey continued from a batch finds a moved input there."""
    path = tmp_path / "p.h5"
    _first_leg(synthetic_spec, path, _without_sources(Framework.build(synthetic_spec)))
    _moved_spec(synthetic_spec, tmp_path / "elsewhere")
    moved = FrameworkSpec(
        alignments={k: str(tmp_path / "elsewhere" / Path(v).name)
                    for k, v in synthetic_spec.alignments.items()},
        charts=synthetic_spec.charts, model=synthetic_spec.model,
        w=synthetic_spec.w, min_occupancy=synthetic_spec.min_occupancy,
        metric=synthetic_spec.metric)
    record = _second_leg(moved, path)
    assert record.archive.n_filled > 0


def _cli(*args):
    from hifuku import cli
    try:
        cli.main([str(a) for a in args])
    except SystemExit as stop:
        return stop.code
    return 0


def test_verify_replays_an_older_file_from_a_data_folder(
        synthetic_spec, tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("HIFUKU_DATA", raising=False)
    path = tmp_path / "p.h5"
    _first_leg(synthetic_spec, path, _without_sources(Framework.build(synthetic_spec)))
    _moved_spec(synthetic_spec, tmp_path / "elsewhere")
    assert _cli("verify", path, "--replay", "leg1:gA") == 1
    assert "HIFUKU_DATA" in capsys.readouterr().out
    assert _cli("verify", path, "--replay", "leg1:gA",
                "--data", tmp_path / "elsewhere") == 0


def test_the_survey_command_continues_after_the_inputs_move(
        synthetic_spec, tmp_path):
    """A batch's framework file names the paths the alignments had.  When
    they have moved, the survey file still holds them, so the batch runs."""
    fw_toml = tmp_path / "framework.toml"
    synthetic_spec.to_toml(fw_toml)
    for label, resume in (("leg1", ""), ("leg2", "leg1")):
        batch = _batch(synthetic_spec, label, resume=resume)
        batch.framework = fw_toml.name
        batch.to_toml(tmp_path / f"{label}.toml")
    path = tmp_path / "p.h5"
    assert _cli("survey", tmp_path / "leg1.toml", path, "--device", "cpu") == 0
    _moved_spec(synthetic_spec, tmp_path / "elsewhere")
    assert _cli("survey", tmp_path / "leg2.toml", path, "--device", "cpu") == 0
    assert {r.label for r in Survey.load(path).runs} == {"leg1", "leg2"}


def test_the_survey_command_refuses_a_framework_file_that_names_other_data(
        synthetic_spec, tmp_path, capsys):
    """A file at a named path that is not the recorded alignment is a
    different input, so the batch is refused."""
    fw_toml = tmp_path / "framework.toml"
    synthetic_spec.to_toml(fw_toml)
    for label, resume in (("leg1", ""), ("leg2", "leg1")):
        batch = _batch(synthetic_spec, label, resume=resume)
        batch.framework = fw_toml.name
        batch.to_toml(tmp_path / f"{label}.toml")
    path = tmp_path / "p.h5"
    assert _cli("survey", tmp_path / "leg1.toml", path, "--device", "cpu") == 0
    p = Path(synthetic_spec.alignments["gA"])
    p.write_text(p.read_text().replace("EEEEFFFFPP", "EEEEFFFFPY"))
    assert _cli("survey", tmp_path / "leg2.toml", path, "--device", "cpu") == 1
    assert "is not the one" in capsys.readouterr().err


def test_inspect_says_whether_the_file_holds_each_alignment(
        synthetic_spec, tmp_path, capsys):
    held, older = tmp_path / "held.h5", tmp_path / "older.h5"
    _first_leg(synthetic_spec, held, Framework.build(synthetic_spec))
    _first_leg(synthetic_spec, older,
               _without_sources(Framework.build(synthetic_spec)))
    _cli("inspect", held)
    assert capsys.readouterr().out.count("held in this file") == 3
    _cli("inspect", older)
    out = capsys.readouterr().out
    assert "held in this file" not in out and out.count("found by digest") == 3
