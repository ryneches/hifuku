import pytest
from hifuku.cli import main

from tests.fixture_inputs import SYNTHETIC_2D as _SYNTH  # noqa: E402
_present = pytest.mark.skipif(
    not (_SYNTH / "geneA.fasta").exists(), reason="synthetic dataset absent")


@_present
def test_survey_writes_loadable_file(tmp_path):
    """The flag form writes a file that loads.  The assertions read what the
    file holds, not how long the survey ran.  500 variations are one
    checkpoint, the shortest survey the command makes.  Each of the three
    records then fills 11, 16 or 22 niches on the host engine of a GB10,
    with 12 threads and with one.  The bound is 4, not 11, because the walk
    can take another path on another libm (macOS CI does).  Four niches
    still ask for a walk and not only a seed."""
    out = tmp_path / "survey.h5"
    main(["survey",
          str(_SYNTH / "geneA.fasta"), str(_SYNTH / "geneB.fasta"),
          str(_SYNTH / "geneC.fasta"), str(out),
          "--device", "cpu", "--model", "jc69",
          "--metric", "branch_score", "--seed", "0",
          "--n-iters", "500", "--no-halt",
          "--description", "smoke", "--author", "t"])
    assert out.exists()
    from hifuku.survey_io import Survey
    s = Survey.load(out)
    assert len(s.alignments) == 3 and len(s.charts) == 1
    assert s.description == "smoke"
    assert len(s.runs) == 1
    filled = [rec.archive.n_filled for _run, rec in s.records()]
    assert all(n >= 4 for n in filled), filled


def test_resolve_model_accepts_uppercase():
    from hifuku.cli import _resolve_model
    model, label = _resolve_model("LG", "protein")
    assert model is not None and label == "lg"


def test_resolve_model_unknown_raises_valueerror():
    from hifuku.cli import _resolve_model
    with pytest.raises(ValueError):
        _resolve_model("nope", "DNA")


def test_inspect_prints_summary(tmp_path, capsys, synthetic_spec):
    from hifuku.batch import Batch, WorkSpec
    from hifuku.framework import Framework
    from hifuku.survey_io import Survey

    framework = Framework.build(synthetic_spec)
    batch = Batch(framework=synthetic_spec, label="tiny",
                  work=[WorkSpec(chart=0, genes=["gA"])],
                  params={"n_iters": 200, "halt": False}, gpu_params={})
    survey = Survey.run(batch, framework, device="cpu", description="hello")
    out = tmp_path / "s.h5"
    survey.save(out, device="cpu", author="ada")

    main(["inspect", str(out)])
    text = capsys.readouterr().out
    assert "hello" in text and "gA" in text
    assert "framework" in text and "digest" in text
    assert "n_filled" in text or "filled" in text.lower()
    assert "4 taxa" in text
    assert "tiny-" in text          # the run is named, so two runs are distinct


def test_inspect_reports_a_framework_with_no_runs(tmp_path, capsys,
                                                  synthetic_spec):
    """A project file before anything has been surveyed in it."""
    from hifuku.framework import Framework
    from hifuku.survey_io import Survey

    out = tmp_path / "project.h5"
    Survey(framework=Framework.build(synthetic_spec)).save(out, device="cpu")
    main(["inspect", str(out)])
    assert "no runs" in capsys.readouterr().out
