from pathlib import Path
import pytest
from hifuku.cli import main

_SYNTH = Path(__file__).resolve().parents[1] / "datasets" / "synthetic_2d"
_present = pytest.mark.skipif(
    not (_SYNTH / "geneA.fasta").exists(), reason="synthetic dataset absent")


@_present
def test_survey_writes_loadable_file(tmp_path):
    out = tmp_path / "survey.h5"
    main(["survey",
          str(_SYNTH / "geneA.fasta"), str(_SYNTH / "geneB.fasta"),
          str(_SYNTH / "geneC.fasta"), str(out),
          "--device", "cpu", "--model", "jc69", "--seed", "0",
          "--n-iters", "3000", "--description", "smoke", "--author", "t"])
    assert out.exists()
    from hifuku.survey_io import Survey
    s = Survey.load(out)
    assert len(s.alignments) == 3 and len(s.charts) == 1
    assert s.description == "smoke"
    chart = s.charts[0]
    assert all(chart.archive(g).n_filled > 0 for g in chart.genes)


def test_survey_requires_three_alignments(tmp_path, capsys):
    with pytest.raises(SystemExit):
        main(["survey", "a.fa", "b.fa", str(tmp_path / "o.h5"),
              "--device", "cpu"])


def test_resolve_model_accepts_uppercase():
    from hifuku.cli import _resolve_model
    model, label = _resolve_model("LG", "protein")
    assert model is not None and label == "lg"


def test_resolve_model_unknown_raises_valueerror():
    from hifuku.cli import _resolve_model
    with pytest.raises(ValueError):
        _resolve_model("nope", "DNA")


def test_inspect_prints_summary(tmp_path, capsys):
    from tests.test_survey_io import build_tiny_survey
    survey = build_tiny_survey()
    out = tmp_path / "s.h5"
    survey.save(out, device="cpu", author="ada")
    main(["inspect", str(out)])
    text = capsys.readouterr().out
    assert "hello" in text and "gA" in text and "author" in text.lower()
    assert "n_filled" in text or "filled" in text.lower()
    assert "4 taxa" in text
